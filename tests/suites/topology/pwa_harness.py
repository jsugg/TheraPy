"""Real-Chromium controls for the isolated PWA topology profiles.

The harness observes the real page without replacing its WebRTC implementation.
Requests are routed through the fixed-upstream proxy so the page keeps the
TURN-edge network alias used to build its TURN URLs, while the browser container
itself remains attached only to ``client_net``. Docker inspection, TURN-edge
control, browser wire evidence, and the isolated SQLite journal are all read at
their real boundaries.
"""

from __future__ import annotations

import json
import os
import socket
import sqlite3
import time
import uuid
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast
from urllib.parse import quote, urlsplit

from playwright.sync_api import (
    Browser,
    BrowserContext,
    Page,
    Request,
    Route,
    sync_playwright,
)
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

type DirectionSelector = Literal["both", "client_to_turn", "turn_to_client"]

APP_HOST = "turn-edge"
# The page must be a secure context or the browser hides the microphone behind
# an undefined `navigator.mediaDevices` and no voice test can even begin. There
# is no certificate authority in these isolated networks and nothing here
# serves TLS: every request for this origin is intercepted below and answered
# from the proxy, so the scheme only has to satisfy the browser. The host must
# stay the TURN edge, because the page builds `turn:<hostname>` from it.
APP_ORIGIN = f"https://{APP_HOST}"
# Each profile runs its own proxy, and the browser can only reach the one on its
# network, so the bridge is named by the same service the isolation check reads.
PROXY_ORIGIN = (
    f"http://{os.environ.get('THERAPY_PWA_PROXY_SERVICE', 'pwa-proxy').strip()}:8080"
)
EDGE_CONTROL_FILE = Path("/signaling/turn-edge-control.json")
EDGE_STATUS_FILE = Path("/signaling/turn-edge-status.json")
APP_DATA_DIR = Path("/app-data")
DOCKER_SOCKET = Path("/var/run/docker.sock")
WIRE_OBSERVER = """
(() => {
  const wire = {
    sent: [],
    received: [],
    nextChannelId: 0,
    withheldAcks: [],
    withholdAcks: false,
  };
  Object.defineProperty(window, "__pwaWire", { value: wire });
  const channelIds = new WeakMap();
  const originalCreate = RTCPeerConnection.prototype.createDataChannel;
  RTCPeerConnection.prototype.createDataChannel = function(...args) {
    const dataChannel = originalCreate.apply(this, args);
    const channelId = wire.nextChannelId++;
    channelIds.set(dataChannel, channelId);
    // This listener is attached before the page can attach its own, so
    // stopping propagation here is the whole of the fault: the answer reached
    // the device and the conversation never learned of it, exactly as when it
    // is lost on the way back.
    dataChannel.addEventListener("message", (event) => {
      if (typeof event.data !== "string") return;
      let payload;
      try {
        payload = JSON.parse(event.data);
      } catch {
        return;
      }
      wire.received.push({ channel_id: channelId, payload });
      if (wire.withholdAcks && payload?.type === "audio_turn_ack") {
        wire.withheldAcks.push({ channel_id: channelId, payload });
        event.stopImmediatePropagation();
      }
    });
    return dataChannel;
  };
  const originalSend = RTCDataChannel.prototype.send;
  RTCDataChannel.prototype.send = function(data) {
    if (typeof data === "string") {
      try {
        wire.sent.push({
          channel_id: channelIds.get(this) ?? -1,
          payload: JSON.parse(data),
        });
      } catch {}
    }
    return originalSend.call(this, data);
  };
})();
"""


@dataclass(frozen=True)
class OfferPost:
    """One offer body observed at the browser request boundary."""

    elapsed_seconds: float
    sdp: str
    description_type: str


@dataclass(frozen=True)
class WireMessage:
    """One parsed data-channel message and the channel that carried it."""

    channel_id: int
    payload: dict[str, object]


@dataclass(frozen=True)
class PeerState:
    """Current browser peer, channel, and owner-visible status evidence."""

    connection: str
    channel: str
    status: str


@dataclass(frozen=True)
class CandidatePair:
    """Candidate types selected by the real Chromium peer."""

    local: str | None
    remote: str | None


@dataclass(frozen=True)
class EdgeSnapshot:
    """Active TURN-edge policy and the counters needed by browser tests."""

    revision: str
    block_udp: bool
    block_tcp: bool
    delay_ms: float
    stall_direction: str
    tcp_connections: int
    udp_client_to_turn_forwarded: int
    udp_turn_to_client_forwarded: int


def _json_object(value: object, name: str) -> dict[str, object]:
    """Validate one external JSON object with string keys."""
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    untyped = cast(dict[object, object], value)
    if not all(isinstance(key, str) for key in untyped):
        raise ValueError(f"{name} keys must be strings")
    return cast(dict[str, object], untyped)


def _json_list(value: object, name: str) -> list[object]:
    """Validate one external JSON list."""
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a JSON list")
    return cast(list[object], value)


def _string(payload: Mapping[str, object], name: str) -> str:
    """Read one required JSON string."""
    value = payload.get(name)
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    return value


def _optional_string(payload: Mapping[str, object], name: str) -> str | None:
    """Read one nullable JSON string."""
    value = payload.get(name)
    if value is not None and not isinstance(value, str):
        raise ValueError(f"{name} must be a string or null")
    return value


def _bool(payload: Mapping[str, object], name: str) -> bool:
    """Read one required JSON boolean."""
    value = payload.get(name)
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


def _int(payload: Mapping[str, object], name: str) -> int:
    """Read one required JSON integer."""
    value = payload.get(name)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    return value


def _float(payload: Mapping[str, object], name: str) -> float:
    """Read one required finite JSON number."""
    value = payload.get(name)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not -float("inf") < number < float("inf"):
        raise ValueError(f"{name} must be finite")
    return number


def _atomic_json_write(path: Path, payload: Mapping[str, object]) -> None:
    """Publish one complete control document with an atomic rename."""
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps(payload, separators=(",", ":"), sort_keys=True),
        encoding="utf-8",
    )
    temporary.replace(path)


class TurnEdgeControl:
    """Publish fault revisions and read the edge's atomic traffic evidence."""

    def configure(
        self,
        *,
        block_udp: bool = False,
        block_tcp: bool = False,
        delay_ms: float = 0.0,
        stall_after_seconds: float | None = None,
        stall_direction: DirectionSelector = "both",
    ) -> EdgeSnapshot:
        """Activate one complete edge policy and wait until it is live."""
        revision = uuid.uuid4().hex
        _atomic_json_write(
            EDGE_CONTROL_FILE,
            {
                "revision": revision,
                "block_udp": block_udp,
                "block_tcp": block_tcp,
                "delay_ms": delay_ms,
                "stall_after_seconds": stall_after_seconds,
                "stall_direction": stall_direction,
                "encrypted_packet_limit": None,
                "encrypted_cutoff_direction": "both",
            },
        )
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            try:
                snapshot = self.status()
            except (FileNotFoundError, json.JSONDecodeError, ValueError):
                time.sleep(0.05)
                continue
            if snapshot.revision == revision:
                return snapshot
            time.sleep(0.05)
        raise AssertionError(
            f"the TURN edge did not activate the browser test revision {revision}"
        )

    def status(self) -> EdgeSnapshot:
        """Validate the edge's current policy and relevant counters."""
        raw: object = json.loads(EDGE_STATUS_FILE.read_text(encoding="utf-8"))
        payload = _json_object(raw, "edge status")
        config = _json_object(payload.get("config"), "edge config")
        counters = _json_object(payload.get("counters"), "edge counters")
        udp_to_turn = _json_object(
            counters.get("udp_client_to_turn"),
            "client-to-TURN counters",
        )
        udp_to_client = _json_object(
            counters.get("udp_turn_to_client"),
            "TURN-to-client counters",
        )
        return EdgeSnapshot(
            revision=_string(config, "revision"),
            block_udp=_bool(config, "block_udp"),
            block_tcp=_bool(config, "block_tcp"),
            delay_ms=_float(config, "delay_ms"),
            stall_direction=_string(config, "stall_direction"),
            tcp_connections=_int(counters, "tcp_connections"),
            udp_client_to_turn_forwarded=_int(udp_to_turn, "forwarded_packets"),
            udp_turn_to_client_forwarded=_int(
                udp_to_client,
                "forwarded_packets",
            ),
        )


class PwaBrowser:
    """One instrumented real page running the production application script."""

    def __init__(
        self,
        browser: Browser,
        context: BrowserContext,
        page: Page,
    ) -> None:
        self.browser = browser
        self.context = context
        self.page = page
        self.offers: list[OfferPost] = []
        self.console_errors: list[str] = []
        self.page_errors: list[str] = []
        self._connection_started_at: float | None = None

    def load(self) -> None:
        """Load the real shell through the fixed-upstream HTTP proxy."""
        self.page.add_init_script(WIRE_OBSERVER)
        self.page.route(f"{APP_ORIGIN}/**", self._proxy_route)
        self.page.on("request", self._observe_request)
        self.page.on(
            "console",
            lambda message: (
                self.console_errors.append(message.text)
                if message.type == "error"
                else None
            ),
        )
        self.page.on("pageerror", lambda error: self.page_errors.append(str(error)))
        response = self.page.goto(
            f"{APP_ORIGIN}/",
            wait_until="domcontentloaded",
            timeout=30_000,
        )
        assert response is not None, (
            "the companion shell returned no HTTP response through its narrow bridge"
        )
        assert response.ok, (
            "the companion shell did not load through its narrow HTTP bridge"
        )
        self.page.wait_for_function(
            "() => typeof startConversation === 'function' && window.Transport",
            timeout=15_000,
        )

    def start_conversation(self) -> None:
        """Start through the real voice dock and begin offer timing."""
        self._connection_started_at = time.monotonic()
        self.page.locator("#mic").click()

    def wait_for_listening(self, timeout_seconds: float = 30.0) -> PeerState:
        """Wait until the peer, data channel, and visible status all carry."""
        try:
            self.page.wait_for_function(
                """() => typeof pc !== "undefined"
                    && pc?.connectionState === "connected"
                    && typeof channel !== "undefined"
                    && channel?.readyState === "open"
                    && document.getElementById("status")?.textContent?.trim()
                        === "listening" """,
                timeout=timeout_seconds * 1000,
            )
        except PlaywrightTimeoutError as exc:
            raise AssertionError(
                "the real browser did not reach listening: " + self.diagnostics()
            ) from exc
        return self.peer_state()

    def wait_for_terminal_failure(self, timeout_seconds: float) -> float:
        """Wait until retry has ended and the visible outage remains on screen."""
        started_at = self._connection_started_at
        if started_at is None:
            raise RuntimeError("the connection attempt has not started")
        try:
            self.page.wait_for_function(
                """() => window.Reconnect?.abandoned === true
                    && window.Transport?.state === "failed"
                    && document.getElementById("network-banner")?.hidden === false
                    && Boolean(
                        document.getElementById("network-banner-text")
                            ?.textContent?.trim(),
                    )""",
                timeout=timeout_seconds * 1000,
            )
        except PlaywrightTimeoutError as exc:
            raise AssertionError(
                "the blocked browser did not settle visibly: " + self.diagnostics()
            ) from exc
        return time.monotonic() - started_at

    def diagnostics(self) -> str:
        """Return bounded page state when a real-browser wait times out."""
        raw = self.page.evaluate(
            """() => ({
                secure_context: window.isSecureContext,
                media_devices: Boolean(navigator.mediaDevices),
                peer: typeof pc === "undefined"
                  ? "undefined" : pc?.connectionState || "none",
                ice: typeof pc === "undefined"
                  ? "undefined" : pc?.iceConnectionState || "none",
                gathering: typeof pc === "undefined"
                  ? "undefined" : pc?.iceGatheringState || "none",
                channel: typeof channel === "undefined"
                  ? "undefined" : channel?.readyState || "none",
                attempt_stage: typeof connectionAttempt === "undefined"
                  ? "undefined" : connectionAttempt?.stage || "none",
                transport: window.Transport?.state || "none",
                cause: window.Transport?.cause || "none",
                reconnecting: window.Reconnect?.recovering || false,
                abandoned: window.Reconnect?.abandoned || false,
                banner_hidden:
                  document.getElementById("network-banner")?.hidden ?? null,
                banner_text:
                  document.getElementById("network-banner-text")
                    ?.textContent?.trim() || "",
                status:
                  document.getElementById("status")?.textContent?.trim() || "",
            })"""
        )
        return json.dumps(
            {
                "page": _json_object(cast(object, raw), "page diagnostics"),
                "offers": len(self.offers),
                "console_errors": self.console_errors[-5:],
                "page_errors": self.page_errors[-5:],
            },
            sort_keys=True,
        )

    def peer_state(self) -> PeerState:
        """Read the page's current transport facts."""
        raw = self.page.evaluate(
            """() => ({
                connection: pc?.connectionState || "none",
                channel: channel?.readyState || "none",
                status: document.getElementById("status")?.textContent?.trim() || "",
            })"""
        )
        payload = _json_object(cast(object, raw), "peer state")
        return PeerState(
            connection=_string(payload, "connection"),
            channel=_string(payload, "channel"),
            status=_string(payload, "status"),
        )

    def selected_candidate_pair(self) -> CandidatePair:
        """Read Chromium's nominated local and remote candidate types."""
        raw = self.page.evaluate(
            """async () => {
                const report = await pc.getStats();
                let pair = null;
                for (const stat of report.values()) {
                  if (stat.type === "transport" && stat.selectedCandidatePairId) {
                    pair = report.get(stat.selectedCandidatePairId);
                    break;
                  }
                }
                if (!pair) {
                  for (const stat of report.values()) {
                    if (stat.type === "candidate-pair"
                        && stat.state === "succeeded" && stat.nominated) {
                      pair = stat;
                      break;
                    }
                  }
                }
                const local = pair ? report.get(pair.localCandidateId) : null;
                const remote = pair ? report.get(pair.remoteCandidateId) : null;
                return {
                  local: local?.candidateType || null,
                  remote: remote?.candidateType || null,
                };
            }"""
        )
        payload = _json_object(cast(object, raw), "selected candidate pair")
        return CandidatePair(
            local=_optional_string(payload, "local"),
            remote=_optional_string(payload, "remote"),
        )

    def drive_tap_voice_turn(self, duration_ms: int = 500) -> str:
        """Send one tap-mode voice turn through the dock's own events."""
        self.page.wait_for_function(
            """() => typeof captureGraph !== "undefined"
                && (captureGraph !== null || captureUnavailable)""",
            timeout=15_000,
        )
        capture_unavailable = cast(
            bool,
            self.page.evaluate("() => captureUnavailable"),
        )
        assert not capture_unavailable, (
            "the browser could not capture the voice recording the owner made"
        )
        self.page.evaluate(
            """() => document.dispatchEvent(
                new CustomEvent(
                    "therapy:voice-start",
                    { detail: { mode: "tap" } },
                ),
            )"""
        )
        self.page.wait_for_function(
            """() => window.__pwaWire.sent.some(
                (entry) => entry.payload?.type === "audio_turn"
                    && entry.payload?.phase === "begin",
            )""",
            timeout=5_000,
        )
        self.page.wait_for_timeout(duration_ms)
        self.page.evaluate(
            """() => document.dispatchEvent(
                new CustomEvent(
                    "therapy:voice-end",
                    { detail: { cancelled: false } },
                ),
            )"""
        )
        self.page.wait_for_function(
            """() => window.__pwaWire.sent.some(
                (entry) => entry.payload?.type === "audio_turn"
                    && entry.payload?.phase === "end",
            )""",
            timeout=5_000,
        )
        messages = self.sent_audio_turns()
        turn_ids = {
            turn_id
            for message in messages
            if isinstance((turn_id := message.payload.get("turn_id")), str)
        }
        assert len(turn_ids) == 1, (
            "the voice recording left the browser under more than one turn id"
        )
        return next(iter(turn_ids))

    def sent_audio_turns(self) -> tuple[WireMessage, ...]:
        """Return every observed outgoing audio-turn message."""
        return tuple(
            message
            for message in self._wire_messages("sent")
            if message.payload.get("type") == "audio_turn"
        )

    def received_audio_acks(self) -> tuple[WireMessage, ...]:
        """Return every observed incoming audio-turn acknowledgement."""
        return tuple(
            message
            for message in self._wire_messages("received")
            if message.payload.get("type") == "audio_turn_ack"
        )

    def withhold_audio_acks(self) -> None:
        """Keep every further acknowledgement from reaching the conversation."""
        self.page.evaluate("() => { window.__pwaWire.withholdAcks = true; }")

    def deliver_audio_acks(self) -> None:
        """Let acknowledgements reach the conversation again."""
        self.page.evaluate("() => { window.__pwaWire.withholdAcks = false; }")

    def wait_for_withheld_ack(
        self,
        turn_id: str,
        *,
        timeout_seconds: float = 10.0,
    ) -> None:
        """Wait until one answer for this turn has been kept from the page."""
        self.page.wait_for_function(
            """(turnId) => window.__pwaWire.withheldAcks.some(
                (entry) => entry.payload?.turn_id === turnId,
            )""",
            arg=turn_id,
            timeout=timeout_seconds * 1000,
        )

    def withheld_audio_acks(self, turn_id: str) -> tuple[WireMessage, ...]:
        """Return the acknowledgements for one turn the page never saw."""
        raw = self.page.evaluate("() => window.__pwaWire.withheldAcks")
        records = _json_list(cast(object, raw), "withheld acknowledgements")
        messages: list[WireMessage] = []
        for index, record in enumerate(records):
            entry = _json_object(record, f"withheld acknowledgement {index}")
            payload = _json_object(
                entry.get("payload"),
                f"withheld acknowledgement payload {index}",
            )
            if payload.get("turn_id") != turn_id:
                continue
            messages.append(
                WireMessage(channel_id=_int(entry, "channel_id"), payload=payload)
            )
        return tuple(messages)

    def outbox_holds(self, turn_id: str) -> bool:
        """Return whether the in-memory outbox still owns one recording."""
        return cast(
            bool,
            self.page.evaluate(
                "(turnId) => audioTurnOutbox.has(turnId)",
                turn_id,
            ),
        )

    def persisted_outbox_holds(self, turn_id: str) -> bool:
        """Return whether IndexedDB still owns one completed recording."""
        return cast(
            bool,
            self.page.evaluate(
                """async (turnId) => {
                    const pending = audioTurnStorageOperations.get(turnId);
                    if (pending) await pending;
                    const database = await audioTurnStorageDatabase;
                    if (!database) return false;
                    return await new Promise((resolve, reject) => {
                      const transaction = database.transaction(
                        [AUDIO_TURN_OUTBOX_STORE],
                        "readonly",
                      );
                      const request = transaction
                        .objectStore(AUDIO_TURN_OUTBOX_STORE).get(turnId);
                      request.onsuccess = () => resolve(Boolean(request.result));
                      request.onerror = () => reject(request.error);
                    });
                }""",
                turn_id,
            ),
        )

    def pending_voice_bubbles(self) -> int:
        """Return how many voice recordings still await terminal disposition."""
        return cast(
            int,
            self.page.evaluate(
                """() => document.querySelectorAll(
                    "#chat .msg.user[data-voice-pending]",
                ).length"""
            ),
        )

    def force_connection_loss(self) -> None:
        """Close the current peer without marking the loss intentional."""
        self.page.evaluate(
            """() => {
                if (!pc) throw new Error("there is no current peer to lose");
                pc.close();
            }"""
        )

    def wait_for_redelivery_and_ack(
        self,
        turn_id: str,
        *,
        timeout_seconds: float = 30.0,
    ) -> None:
        """Wait for a replacement channel to resend and receive acceptance."""
        self.page.wait_for_function(
            """(turnId) => {
                const ends = window.__pwaWire.sent.filter(
                  (entry) => entry.payload?.type === "audio_turn"
                    && entry.payload?.turn_id === turnId
                    && entry.payload?.phase === "end",
                );
                const accepted = window.__pwaWire.received.some(
                  (entry) => entry.payload?.type === "audio_turn_ack"
                    && entry.payload?.turn_id === turnId
                    && entry.payload?.status === "accepted",
                );
                return new Set(ends.map((entry) => entry.channel_id)).size >= 2
                  && accepted
                  && !audioTurnOutbox.has(turnId)
                  && channel?.readyState === "open"
                  && document.getElementById("status")?.textContent?.trim()
                    === "listening";
            }""",
            arg=turn_id,
            timeout=timeout_seconds * 1000,
        )

    def close(self) -> None:
        """Release the page and peer without hiding test failures."""
        try:
            self.page.evaluate(
                """async () => {
                    if (typeof disconnectVoice === "function") {
                      await disconnectVoice();
                    }
                }"""
            )
        except Exception:
            pass
        self.context.close()
        self.browser.close()

    def _proxy_route(self, route: Route) -> None:
        request_url = urlsplit(route.request.url)
        if request_url.scheme != "https" or request_url.netloc != APP_HOST:
            route.abort("blockedbyclient")
            return
        path = request_url.path or "/"
        if request_url.query:
            path = f"{path}?{request_url.query}"
        response = route.fetch(url=f"{PROXY_ORIGIN}{path}", timeout=20_000)
        route.fulfill(response=response)

    def _observe_request(self, request: Request) -> None:
        request_url = urlsplit(request.url)
        if request.method != "POST" or request_url.path != "/api/offer":
            return
        started_at = self._connection_started_at
        if started_at is None:
            raise AssertionError("the browser posted an offer before activation")
        raw_body = request.post_data
        if raw_body is None:
            raise AssertionError("the browser posted an offer without a JSON body")
        raw: object = json.loads(raw_body)
        payload = _json_object(raw, "offer body")
        self.offers.append(
            OfferPost(
                elapsed_seconds=time.monotonic() - started_at,
                sdp=_string(payload, "sdp"),
                description_type=_string(payload, "type"),
            )
        )

    def _wire_messages(
        self, direction: Literal["sent", "received"]
    ) -> list[WireMessage]:
        raw = self.page.evaluate(
            "(direction) => window.__pwaWire[direction]",
            direction,
        )
        records = _json_list(cast(object, raw), f"{direction} wire messages")
        messages: list[WireMessage] = []
        for index, record in enumerate(records):
            entry = _json_object(record, f"{direction} wire message {index}")
            messages.append(
                WireMessage(
                    channel_id=_int(entry, "channel_id"),
                    payload=_json_object(
                        entry.get("payload"),
                        f"{direction} wire payload {index}",
                    ),
                )
            )
        return messages


def pwa_browser() -> Iterator[PwaBrowser]:
    """Yield one isolated real Chromium context and always release it."""
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            headless=True,
            args=[
                "--autoplay-policy=no-user-gesture-required",
                "--disable-dev-shm-usage",
                "--no-sandbox",
                "--use-fake-device-for-media-stream",
                "--use-fake-ui-for-media-stream",
            ],
        )
        context = browser.new_context(
            ignore_https_errors=True,
            permissions=["microphone"],
            service_workers="block",
        )
        page = context.new_page()
        harness = PwaBrowser(browser, context, page)
        try:
            harness.load()
            yield harness
        finally:
            harness.close()


def count_stored_user_turns(turn_id: str) -> int:
    """Count isolated stored user rows carrying one browser turn id."""
    database_path = APP_DATA_DIR / "therapy-v2.db"
    connection = sqlite3.connect(
        f"file:{database_path}?mode=ro",
        uri=True,
        timeout=1.0,
    )
    try:
        row = connection.execute(
            """
            SELECT COUNT(*)
            FROM turns
            WHERE role = 'user' AND client_turn_id = ?
            """,
            (turn_id,),
        ).fetchone()
    finally:
        connection.close()
    if row is None or len(row) != 1 or not isinstance(row[0], int):
        raise ValueError("the isolated journal returned an invalid turn count")
    return row[0]


def wait_for_stored_user_turn(turn_id: str, timeout_seconds: float = 10.0) -> int:
    """Wait until the isolated application durably stores one user turn."""
    deadline = time.monotonic() + timeout_seconds
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            count = count_stored_user_turns(turn_id)
        except (OSError, sqlite3.Error, ValueError) as exc:
            last_error = exc
        else:
            if count > 0:
                return count
        time.sleep(0.05)
    detail = f": {last_error}" if last_error is not None else ""
    raise AssertionError(
        f"the server did not durably store the owner's voice turn in time{detail}"
    )


def assert_runtime_network_isolation() -> None:
    """Prove the two WebRTC peers share no running Docker network."""
    app_service = _required_environment("THERAPY_PWA_APP_SERVICE")
    browser_service = _required_environment("THERAPY_PWA_BROWSER_SERVICE")
    proxy_service = _required_environment("THERAPY_PWA_PROXY_SERVICE")
    project = _current_compose_project()

    app_networks = _service_networks(project, app_service)
    browser_networks = _service_networks(project, browser_service)
    coturn_networks = _service_networks(project, "coturn")
    edge_networks = _service_networks(project, "turn-edge")
    proxy_networks = _service_networks(project, proxy_service)
    server_probe_networks = _service_networks(project, "server-probe")
    client_probe_networks = _service_networks(project, "client-probe")

    assert len(app_networks) == 1, (
        "the server-side WebRTC peer joined more than its isolated network"
    )
    assert len(browser_networks) == 1, (
        "the browser WebRTC peer joined more than its isolated network"
    )
    assert app_networks.isdisjoint(browser_networks), (
        "the browser and server peers shared a network that could bypass TURN"
    )
    assert server_probe_networks == app_networks, (
        "the application left the server-only network used by the topology control"
    )
    assert client_probe_networks == browser_networks, (
        "the browser left the client-only network used by the topology control"
    )
    assert edge_networks == browser_networks, (
        "the TURN fault edge left the browser's isolated client network"
    )
    assert coturn_networks == app_networks | browser_networks, (
        "coturn did not remain the relay joining both peer-facing networks"
    )
    assert proxy_networks == app_networks | browser_networks, (
        "the fixed HTTP proxy did not join exactly the two isolated networks"
    )


def _required_environment(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"{name} must name one Compose service")
    return value


def _current_compose_project() -> str:
    inspect = _container_inspect(_required_environment("HOSTNAME"))
    config = _json_object(inspect.get("Config"), "current container config")
    labels = _json_object(config.get("Labels"), "current container labels")
    project = labels.get("com.docker.compose.project")
    if not isinstance(project, str) or not project:
        raise ValueError("current container has no Compose project label")
    return project


def _service_networks(project: str, service: str) -> set[str]:
    filters = quote(
        json.dumps(
            {
                "label": [
                    f"com.docker.compose.project={project}",
                    f"com.docker.compose.service={service}",
                ]
            },
            separators=(",", ":"),
        ),
        safe="",
    )
    raw = _docker_get(f"/containers/json?filters={filters}")
    containers = _json_list(raw, f"{service} containers")
    if len(containers) != 1:
        raise AssertionError(
            f"the topology could not identify exactly one running {service} container"
        )
    summary = _json_object(containers[0], f"{service} container")
    container_id = _string(summary, "Id")
    inspect = _container_inspect(container_id)
    settings = _json_object(inspect.get("NetworkSettings"), f"{service} settings")
    networks = _json_object(settings.get("Networks"), f"{service} networks")
    return set(networks)


def _container_inspect(container: str) -> dict[str, object]:
    raw = _docker_get(f"/containers/{quote(container, safe='')}/json")
    return _json_object(raw, f"{container} inspection")


def _docker_get(path: str) -> object:
    """Read one Docker Engine JSON response over the mounted Unix socket."""
    if not DOCKER_SOCKET.exists():
        raise FileNotFoundError("the Docker inspection socket is unavailable")
    request = (
        f"GET {path} HTTP/1.1\r\n"
        "Host: docker\r\n"
        "Accept: application/json\r\n"
        "Connection: close\r\n\r\n"
    ).encode("ascii")
    chunks: list[bytes] = []
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(10.0)
        client.connect(str(DOCKER_SOCKET))
        client.sendall(request)
        while chunk := client.recv(65_536):
            chunks.append(chunk)
    response = b"".join(chunks)
    head, separator, body = response.partition(b"\r\n\r\n")
    if not separator:
        raise ValueError("Docker inspection returned no HTTP body")
    status_line = head.splitlines()[0].decode("ascii", errors="replace")
    if " 200 " not in status_line:
        raise RuntimeError(f"Docker inspection failed: {status_line}")
    headers = {
        name.strip().lower(): value.strip().lower()
        for line in head.splitlines()[1:]
        if b":" in line
        for name, value in (line.split(b":", 1),)
    }
    if headers.get(b"transfer-encoding") == b"chunked":
        body = _decode_chunked(body)
    return cast(object, json.loads(body))


def _decode_chunked(body: bytes) -> bytes:
    """Decode a bounded HTTP/1.1 chunked response from the Docker socket."""
    decoded = bytearray()
    remaining = body
    while True:
        raw_size, separator, remaining = remaining.partition(b"\r\n")
        if not separator:
            raise ValueError("Docker chunked response has no size delimiter")
        size = int(raw_size.split(b";", 1)[0], 16)
        if size == 0:
            return bytes(decoded)
        if len(remaining) < size + 2:
            raise ValueError("Docker chunked response ended early")
        decoded.extend(remaining[:size])
        if remaining[size : size + 2] != b"\r\n":
            raise ValueError("Docker chunked response has no data delimiter")
        remaining = remaining[size + 2 :]
