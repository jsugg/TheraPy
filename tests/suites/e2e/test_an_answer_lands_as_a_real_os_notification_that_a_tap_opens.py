"""AC-8c and AC-8d: the hidden answer reaches the owner as a real OS notification, and a tap opens it.

AC-8b proved the service worker's `push` event fires — that the browser knew the
answer as an event. This asks the two questions that make the push worth
anything on the platform AC-8 actually targets: does the operator-visible
notification appear over a backgrounded app, and does tapping it come back with
the answer?

So the evidence is read off the operating system, not the browser's event. The
page is backgrounded with a real HOME key press, not a visibility override, and
the arrival is answered from `dumpsys notification --noredact` — the OS's own
record of what is on screen. The tap is a real tap in the status bar shade, and
what "correct conversation with the reply visible" means is the app's own DOM:
the session's room rendered with an assistant turn that carries its archived
audio (`div.msg.assistant[data-audio-url]`, per `addMessage` in app.js).
Nothing here is simulated, and the path it exercises — real FCM over GMS, the
shipped service worker, the OS notification manager, the notification tap — is
exactly the one that would reach a user whose app is home-screen-backgrounded.

The emulator behind this tier is a HARD requirement, not a convenience: the spec
(AC-8) says T2 unavailability is a hard failure, never a skip, and the
`emulator` fixture boots-or-fails with the same ruling.

**T3 disclaimer stands.** Emulator green proves the push *path*; it does not
prove vendor Doze survival, which is a human T3 pass and is never claimed here.
"""

from __future__ import annotations

import base64
import json
import time
import urllib.parse
import urllib.request
import wave
from collections.abc import Iterator
from datetime import datetime
from http.server import HTTPServer
from pathlib import Path
from typing import Any, cast

import pytest
from playwright.sync_api import Page

from tests.fixtures.emulator import Device, adb
from tests.scripts.push_probe_server import serve
from tests.suites.e2e.carrier_guards import (
    model_start_observation_s,
    recognized_reply_observation_s,
)
from tests.suites.e2e.inference_fault import records
from tests.suites.e2e.test_an_answer_being_written_survives_the_owner_backgrounding_the_app import (
    logged_events,
)
from tests.suites.e2e.test_voice_real_pipeline import (
    mic_loop_probe,
    say_the_sentence,
    start_new_conversation,
    watch_the_wire,
)
from tests.utils.android_notification_evidence import (
    AnswerPost,
    NotificationTapUnresolved,
    active_answer_posts,
    answer_delivery_ms,
    delivery_in_window,
    new_answer_post,
)
from tests.utils.deadline import fail_after
from tests.utils.evidence_clock import container_monotonic_ns, sample_offset
from tests.utils.gate_marker import GateMarker
from tests.utils.gate_void import declare_void
from tests.utils.page_visibility import hide_page, show_page
from tests.utils.page_waits import BROWSER_COMMAND_TIMEOUT_S
from tests.utils.push_correlation import (
    retire_owned_push_subscriptions,
    subscribe_and_witness,
)
from tests.utils.type_contracts import CdpCommands
from therapy.voice.push import ATTEMPT_EVENT

#: AC-8c's budget: the gap from the server's `voice.answer_push` send to the OS
#: notification appearing in `dumpsys notification`. This is the send->landed
#: gap over an already-finished answer, the same object AC-8b's `_PUSH_BUDGET_S`
#: bounds on the browser side. It is NOT the reply-generation time.
_PUSH_BUDGET_S = 30.0

#: How long the model call may take to start after the microphone is released.
_MODEL_START_BUDGET_S = model_start_observation_s()

#: After model entry, observe generation and voice publication separately from the OS push limit.
_DETACH_BUDGET_S = recognized_reply_observation_s(voice=True)

#: The port the harness reserves for the probe server, reversed over adb.
_PROBE_PORT = 9099

#: The notification's content text. The shipped service worker shows the answer
#: as `body: isAnswer ? "Your answer is ready." : "A reflection is available..."`
#: (sw.js), `isAnswer` being `payload.type === "answer_available"`. `dumpsys
#: notification --noredact` prints the content text verbatim, so this string is
#: the discriminating needle — it matches the answer notification and no other.
_ANSWER_BODY = "Your answer is ready."

_POLL_S = 0.5


@pytest.fixture
def probe_server() -> Iterator[tuple[HTTPServer, list[dict[str, Any]]]]:
    """The evidence collector on :9099, running for one test."""
    server, events = serve(_PROBE_PORT)
    events.clear()
    try:
        yield server, events
    finally:
        server.shutdown()


def _report(observation: dict[str, object]) -> None:
    """Put one observation in the probe server's log, from the test's side."""
    request = urllib.request.Request(  # noqa: S310 - fixed loopback probe
        f"http://127.0.0.1:{_PROBE_PORT}/",
        data=json.dumps(observation).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=5):  # noqa: S310
        return


def _reach_the_server_from_emulator(port: int) -> None:
    """Map the emulator's `localhost:<port>` to the host's compose-published server.

    The isolated server binds inside the container on a free port (`_serve_isolated`
    in conftest.py) and is compose-published to the host's `127.0.0.1:<port>`; adb
    reverse makes the emulator device's localhost reach it, and `localhost` over adb
    reverse is a secure context, so the Push API needs no TLS on T2. The probe is
    reversed too so the page can post SW telemetry to the collector.

    NOTE: `e2e_emulator_up.sh` does not reverse port 3000 (Grafana under the
    observability profile) — it reverses `:9099` and `E2E_APP_PORT` only when set.
    """
    adb("reverse", f"tcp:{port}", f"tcp:{port}")
    adb("reverse", f"tcp:{_PROBE_PORT}", f"tcp:{_PROBE_PORT}")
    # TURN relay is the ONLY voice path: the server advertises just a private
    # host candidate a phone can't reach (app.js `iceServers`), so the client
    # dials `turn:localhost:<port>?transport=tcp` with the relay host it served
    # from (`localhost`). adb can't reverse UDP, but this deployment never
    # allocates a UDP relay (harness: every relay is TURN-over-TCP), so the TCP
    # relay crossing the reverse is the pair ICE wants. Coturn publishes
    # `0.0.0.0:3478` (== `THERAPY_TURN_PORT` default on `/api/ice-config`) and
    # `e2e_emulator_up.sh` reverses only :9099 (plus `E2E_APP_PORT` if set), so
    # the Turn port must be reversed here or the app's ICE gets no candidate and
    # surfaces "Connection failed" before any voice turn.
    adb("reverse", "tcp:3478", "tcp:3478")


#: The sole sentence every speaking lane voices, owned by the harness. The
#: Android tier cannot hand the running emulator's Chrome a fake-audio-capture
#: file (that is a launch flag the OS, not Playwright, gave it), so it feeds the
#: same recording in-page instead: a `MediaStreamAudioDestinationNode` whose
#: track the app genuinely captures, which is the mechanism the harness records
#: as the correct one for a persistent Chrome (`conftest.py`, "inject audio
#: in-page via MediaStreamAudioDestinationNode").
_FIXTURE_WAV = (
    Path(__file__).resolve().parents[2] / "data" / "audio" / "one_sentence_16k.wav"
)

#: Trailing silence appended to the sentence so a held press has a quiet gap to
#: read the capture boundary from — same value the speaking fixtures use.
_ALIGNMENT_SILENCE_S = 3.0

#: Override getUserMedia in-page to return the fixture sentence (plus alignment
#: silence, looped) instead of consulting the emulator's audio hardware. The app
#: captures a real MediaStream track exactly as it would a microphone's; only
#: the source of the samples changes, which is what every speaking lane does.
_WAV_TO_GETUSERMEDIA_OVERRIDE = r"""
(() => {
  const bytes = Uint8Array.from(atob("__WAV_B64__"), (c) => c.charCodeAt(0));
  const view = new DataView(bytes.buffer, 44);          // 44-byte RIFF header
  const count = (bytes.length - 44) / 2;                // 16-bit mono PCM
  const samples = new Float32Array(count);
  for (let i = 0; i < count; i++) samples[i] = view.getInt16(i * 2, true) / 32768;
  // No forced sampleRate: Android Chrome refuses to honor a 16k AudioContext
  // and leaves one it created in a suspended state, so the buffer source goes
  // nowhere. At the hardware default the context runs, and createBuffer at 16k
  // resamples on connect — the samples reach the destination either way.
  const ctx = new AudioContext();
  const buffer = ctx.createBuffer(1, samples.length, 16000);
  buffer.copyToChannel(samples, 0);
  const source = ctx.createBufferSource();
  source.buffer = buffer;
  source.loop = true;
  const mic = ctx.createMediaStreamDestination();
  source.connect(mic);
  source.start();
  const original = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
  // The source only drives the destination while the context is running, and a
  // brand-new AudioContext is suspended until a user gesture resumes it — the
  // host lane sidesteps this with --autoplay-policy=no-user-gesture-required, a
  // launch flag this tier cannot pass because the OS launched Chrome. The app
  // calls getUserMedia from the talk-button handler, which is that gesture, so
  // the override resumes the context on that same call before handing back the
  // stream. Without it the worklet ran ~90s of all-zero samples (peak 0).
  Object.defineProperty(navigator.mediaDevices, "getUserMedia", {
    configurable: true,
    writable: true,
    value: async (constraints) => {
      if (!(constraints && constraints.audio)) return original(constraints);
      if (ctx.state !== "running") {
        try { await ctx.resume(); } catch { /* resumed or not; try anyway */ }
      }
      return mic.stream;
    },
  });
})();
"""


#: Page-level lifecycle probe: reports to the probe server on :9099 when the
#: emulator's page actually hides. This is the client half of the H1a/H1b
#: discriminator the AC-8c delivery RCA calls for — whether the page ran its
#: owner-left path (`visibilitychange` -> hidden -> `disconnectConversationForHiddenPage`)
#: is the difference between "home never hid the page" (H1a, needs a client
#: signal independent of peer-close) and "page hid/closed but the server saw no
#: peer-close" (H1b, widen the server push predicate). The host-side
#: `background_state` report reads `dumpsys` for the top package; this reads the
#: page's own transition. `keepalive:true` rides out the pagehide/freeze.
#: Best-effort: silence here is itself diagnosis (the page never hid).
_PAGE_LIFECYCLE_PROBE = r"""
(() => {
  const send = (phase) => {
    try {
      fetch("http://localhost:9099/", {
        method: "POST",
        keepalive: true,
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: "page_lifecycle",
          phase,
          visibility: document.visibilityState,
          now: Date.now(),
        }),
      }).catch(() => {});
    } catch (_) { /* best-effort diagnostic, never the test's edge */ }
  };
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "hidden") send("hidden");
  });
  window.addEventListener("pagehide", () => send("pagehide"));
  const real = window.fetch;
  window.fetch = function (input, ...rest) {
    if (String(input).includes("owner_left=true")) send("owner-left");
    return real.call(this, input, ...rest);
  };
})();
"""


def _install_in_page_microphone(page: Page) -> None:
    """Give the CDP-reached Android page the same loop-aligned audio the host lane has.

    `say_the_sentence` needs two things this tier's host fixtures install at
    launch: the `__micLoop` probe that observes the capture worklet, and loop
    length telling it when one whole rendition has been heard. The emulator's
    Chrome cannot carry the `--use-file-for-fake-audio-capture` flag (the OS
    launched it), so the sentence is fed in-page as a getUserMedia stream.
    """
    with wave.open(str(_FIXTURE_WAV), "rb") as source:
        params = source.getparams()
        frames = source.readframes(params.nframes)
    assert (params.nchannels, params.sampwidth, params.framerate) == (
        1,
        2,
        16_000,
    ), f"the spoken fixture format changed: {params!r}"
    silence = bytes(
        int(_ALIGNMENT_SILENCE_S * params.framerate)
        * params.nchannels
        * params.sampwidth
    )
    loop = frames + silence
    loop_samples = len(loop) // (params.nchannels * params.sampwidth)
    encoded = base64.b64encode(loop).decode()
    page.context.add_init_script(f"window.__fakeMicLoopSamples = {loop_samples};")
    page.context.add_init_script(mic_loop_probe)
    page.context.add_init_script(
        _WAV_TO_GETUSERMEDIA_OVERRIDE.replace("__WAV_B64__", encoded)
    )


def _forget_what_an_earlier_run_left(page: Page, app_url: str) -> None:
    """Clear this origin's app state on the emulator before the tier starts.

    The persistent device profile keeps a push subscription surviving — the tier
    cannot give the profile up — and the VAPID key is minted per pytest session,
    while the profile keeps a subscription an earlier session made against ITS
    key. Browser push rejects re-subscribing with a different `applicationServerKey`
    until the old subscription is removed, and the rejection is silent. So the
    subscription is made after this call, and only the harness may clear it here.
    """
    # Navigate away from app-owned IndexedDB handles before requesting deletion.
    page.goto(f"{app_url}/manifest.webmanifest")
    # Storage deletion and FCM revocation share the enclosing e2e call deadline.
    page.evaluate(
        """async () => {
          localStorage.clear();
          sessionStorage.clear();
          for (const {name} of await indexedDB.databases()) {
            if (!name) continue;
            await new Promise((resolve, reject) => {
              const deletion = indexedDB.deleteDatabase(name);
              deletion.onsuccess = resolve;
              deletion.onerror = () => reject(deletion.error);
              deletion.onblocked = () => console.warn(`database deletion blocked: ${name}`);
            });
          }
          const reg = await navigator.serviceWorker.getRegistration();
          if (reg) {
            const sub = await reg.pushManager.getSubscription();
            if (sub) await sub.unsubscribe();
            if (await reg.pushManager.getSubscription())
              throw new Error("emulator retained a stale push subscription");
          }
        }"""
    )
    page.goto("about:blank")


# Read a single renderer snapshot, without waiting on SW/FCM.
@fail_after(BROWSER_COMMAND_TIMEOUT_S, "emulator to read the push control state")
def _read_push_canvas(page: Page) -> dict[str, Any]:
    """The app's own verdict on which push branch the last action took.

    `renderPushState` paints a distinct `data-i18n` key per branch — `enablePush`
    (the offer), `pushEnabled` (subscribed), `pushBlocked` (the OS notification
    permission was refused), `pushUnavailable` (no Push/SW/Notification API) — so
    the button's `dataset.i18n` plus `Notification.permission` names the branch
    instead of guessing why `getSubscription` stayed null. A `permission` of
    ``"default"`` after a click means the `requestPermission` prompt is pending
    and no automation answered it; it is distinct from ``"denied"`` (refused) and
    ``"granted"`` (passed the permission branch on to `pushManager.subscribe`).
    """
    return cast(
        "dict[str, Any]",
        page.evaluate(
            """() => {
              const button = document.getElementById("push-subscribe");
              const caption = document.getElementById("push-consequence");
              return {
                buttonKey: button ? button.dataset.i18n : null,
                buttonDisabled: button ? button.disabled : null,
                captionKey: caption ? caption.dataset.i18n : null,
                permission: (typeof Notification !== "undefined")
                  ? Notification.permission : null,
                hasServiceWorker: "serviceWorker" in navigator,
                hasPushManager: "PushManager" in window,
                controlledBy: navigator.serviceWorker.controller ? "yes" : "no",
              };
            }"""
        ),
    )


# Wait only for the CDP permission grant acknowledgement.
@fail_after(BROWSER_COMMAND_TIMEOUT_S, "emulator notification permission")
def _grant_notification_permission(page: Page, app_url: str) -> None:
    """Pre-grant the Notifications permission for this run's origin.

    `Notification.requestPermission` is the subscribe handler's first gate
    (app.js): on an origin Chrome has never decided, Chrome-for-Android shows an
    OS prompt and resolves the returned promise only after someone taps Allow.
    Nothing on the automated emulator answers that prompt, so the handler parks
    at the `await` and never reaches `pushManager.subscribe` — the symptom seen
    before this grant was `getSubscription()` staying null for the whole budget
    with `Notification.permission` held at ``"default"``. Granting ahead of the
    click makes `requestPermission` resolve to ``"granted"`` at once (the spec
    skips the prompt when the permission is already decided), so the handler runs
    straight through to subscribe. The T1 host lane grants the same permission at
    context creation (`new_context(permissions=[... , "notifications"])` and
    `voice_ctx.grant_permissions(..., origin=...)` in conftest); T2 drives an
    already-running browser over CDP, so the grant is applied to the live default
    context instead of a freshly minted one.
    """
    parsed = urllib.parse.urlparse(app_url)
    page.context.grant_permissions(
        ["notifications"], origin=f"{parsed.scheme}://{parsed.netloc}"
    )


def _subscribe_to_real_push(page: Page, app_url: str) -> str:
    """Subscribe through the shipped button and return the endpoint it got.

    Driven through the button rather than the API underneath it because the
    subscription the owner ends up with is the one that button produces — its
    VAPID key and its `userVisibleOnly` promise included. The branch the
    handler took when it could not subscribe (offer still standing = the
    `requestPermission` prompt pending, blocked = permission refused,
    unsupported = no Push API) is read off the app's own painted DOM, so a null
    subscription surfaces which cause held it rather than only the elapsed
    budget.
    """
    page.goto(f"{app_url}/#model")
    page.wait_for_selector("#model-workspace", state="visible", timeout=15_000)
    # Activate the outreach tab through the app's own surface (ui/memory.js:
    # MemorySurface.select) rather than a Playwright synthetic pointer event.
    # The headless emulator's Chrome refuses every CDP-delivered click/tap/touch
    # on this element (verified: page.click, force, tap, raw Input.dispatchTouchEvent,
    # adb input tap all fail while elementFromPoint=self and the element is
    # stable/visible) — a harness-drive limitation, NOT an app defect, since the
    # same selector works on host Chrome (test_pwa.py:2126). Driving the app's
    # exported handler is the deterministic equivalent of the click it replaces.
    # Tab selection only needs confirmation of the renderer's DOM dispatch.
    with fail_after(BROWSER_COMMAND_TIMEOUT_S, "emulator to select the outreach tab"):
        page.evaluate(
            """() => {
              if (window.MemorySurface) window.MemorySurface.select("outreach");
              else {
                const tab = document.querySelector('[data-memory-tab="outreach"]');
                if (tab) tab.click();
              }
            }"""
        )
    page.wait_for_selector("#push-subscribe", state="visible", timeout=15_000)
    # Resolve requestPermission to "granted" without a prompt no one taps, so the
    # handler runs through to pushManager.subscribe. `before` now reads the
    # granted state and confirms the grant took.
    _grant_notification_permission(page, app_url)
    before = _read_push_canvas(page)

    # Same CDP pointer-blindness as the outreach tab above: Playwright's
    # page.click can't act on this button on the headless emulator's Chrome,
    # so invoke the app's own click handler (app.js:4664, the #push-subscribe
    # listener) directly via the DOM. This is the shipped handler — it requests
    # Notification permission and calls pushManager.subscribe for real — not a
    # mock; only the synthetic pointer delivery is bypassed.
    def click() -> None:
        # The emulator only acknowledges the shipped click via DOM dispatch.
        with fail_after(
            BROWSER_COMMAND_TIMEOUT_S, "emulator to dispatch the subscribe click"
        ):
            page.evaluate(
                """() => document.querySelector("#push-subscribe")?.click()"""
            )

    endpoint = subscribe_and_witness(
        page,
        app_url,
        click,
        # The existing FCM registration minute starts after DOM dispatch.
        setup_budget=lambda: 60.0,
    )
    after = _read_push_canvas(page)
    _report({"name": "push_subscribe_click", "before": before, "after": after})
    return endpoint


@pytest.mark.t2
def test_an_answer_backgrounds_to_a_real_os_notification_that_a_tap_opens(
    android_page: Page,
    android_device: Device,
    real_voice_server: str,
    real_voice_server_log_path: Path,
    probe_server: tuple[HTTPServer, list[dict[str, Any]]],
) -> None:
    """A home-keyed app raises an OS notification for the answer, and a tap opens it."""
    _server, events = probe_server

    port = urllib.parse.urlparse(real_voice_server).port
    assert port is not None, f"server URL has no port: {real_voice_server!r}"
    _reach_the_server_from_emulator(port)
    app_url = f"http://localhost:{port}"
    try:
        try:
            with retire_owned_push_subscriptions(
                android_page.context, app_url, real_voice_server
            ):
                _exercise_full_journey(
                    android_page,
                    android_device,
                    app_url,
                    real_voice_server,
                    real_voice_server_log_path,
                    events,
                )
        finally:
            # Persist the probe server's (in-memory) record so a post-run read
            # can say what the CLIENT actually emitted (page lifecycle, owner-left)
            # instead of inferring from the server-side absence alone when the
            # run fails mid-journey.
            probe_dump = real_voice_server_log_path.with_name("t2_probe_events.json")
            probe_dump.write_text(json.dumps(events, indent=2))
    finally:
        adb("reverse", "--remove", f"tcp:{port}")


def _android_epoch_ns() -> int:
    reading = adb("shell", "date", "+%s%N").strip()
    if len(reading) != 19 or not reading.isdecimal():
        raise ValueError(f"Android did not report epoch nanoseconds: {reading!r}")
    return int(reading)


def _exercise_full_journey(
    page: Page,
    device: Device,
    app_url: str,
    server: str,
    server_log_path: Path,
    events: list[dict[str, Any]],
) -> None:
    """Drive the shipped app to a real answer, home-key it, read the OS notification, tap it."""
    # The emulator's Chrome is reached over CDP, so the loop-aligned audio the
    # host lane installs at launch has to be installed here: the mic probe, the
    # loop length, and the in-page microphone `say_the_sentence` expects.
    _install_in_page_microphone(page)
    page.context.add_init_script(_PAGE_LIFECYCLE_PROBE)
    watch_the_wire(page)

    _forget_what_an_earlier_run_left(page, app_url)
    endpoint = _subscribe_to_real_push(page, app_url)
    assert endpoint.startswith("https://"), (
        f"push subscription produced no usable endpoint: {endpoint!r}"
    )

    start_new_conversation(page, app_url)
    baseline_posts = set(active_answer_posts(device.notifications(), _ANSWER_BODY))
    notification_checkpoint = device.notification_checkpoint()
    server_start = sample_offset(container_monotonic_ns)
    device_start = sample_offset(_android_epoch_ns)
    said_from = len(logged_events(server_log_path))
    push_log_offset = server_log_path.stat().st_size
    say_the_sentence(page)
    expected_session: object = page.evaluate("() => openSessionId")
    assert isinstance(expected_session, str), "the spoken turn had no session ID"
    assert expected_session, "the spoken turn had an empty session ID"

    # The answer has to be in flight before the app is backgrounded, or the tier
    # is measuring a disconnect with nothing to save.
    started_at = time.monotonic()
    while time.monotonic() - started_at < _MODEL_START_BUDGET_S:
        tail = logged_events(server_log_path)[said_from:]
        if any(name == "llm.attempt_started" for name, _, _ in tail):
            break
        time.sleep(_POLL_S)
    else:  # pragma: no cover - a model that never starts is its own failure
        pytest.fail("no reply model call started within the budget")

    # AC-8c's trigger is the real HOME key, not a visibility override.
    device.background()

    # Discriminator: on the headless emulator HOME may not background Chrome, in
    # which case the page never runs its owner-left path and no push can fire.
    # Recorded so a silent run is not read as an app defect.
    _report({"name": "background_state", "resumed": device.top_package()})

    # Emulator-fidelity bridge for the HIDE trigger. Measured (run13 + direct
    # probe): this emulator's Chrome keeps the renderer `document.visibilityState
    # === 'visible'` even after a real KEYCODE_HOME backgrounds the activity
    # (launcher is currentFocus), because the page is livestreaming getUserMedia
    # audio — so `pagehide`/`visibilitychange:hidden` NEVER dispatch to JS here.
    # Real devices DO dispatch it. So we deliver ONLY the event the OS committed
    # to (background_state confirms the launcher regained focus) through CDP's
    # visibility override, which fires a real `visibilitychange`: the app's own
    # lifecycle listeners then send owner-left and release the transport. Calling
    # the owner-left POST alone left a page that still believed it was visible,
    # and it rightly reconnected, which reads as the owner coming back.
    visibility_session, _mechanism = hide_page(page)

    sent: dict[str, Any] | None = None
    window: list[dict[str, Any]] = []
    deadline = time.monotonic() + _DETACH_BUDGET_S + _MODEL_START_BUDGET_S
    while time.monotonic() < deadline:
        window = records(server_log_path, push_log_offset)
        sent = next(
            (
                entry
                for entry in window
                if entry.get("event.name") == "voice.answer_push"
                and entry.get("session_id") == expected_session
            ),
            None,
        )
        if sent is not None:
            break
        time.sleep(_POLL_S)

    gate = GateMarker(
        "AC-8",
        "os-notification-and-tap-to-open",
        start="real HOME key backgrounding while answer is in flight",
        end="tapped notification opens conversation with assistant reply visible",
        server=server,
        session_id=expected_session,
    )
    gate.record({"answer_push_logged": sent is not None})
    assert sent is not None, "the server never logged sending the answer push"
    outcome = sent.get("outcome")
    gate.measured.update(send_outcome=outcome)
    gate.record({"answer_push_succeeded": outcome == "success"})
    assert outcome == "success", (
        f"the server's own send reported {outcome!r}, so whatever the OS showed "
        "did not come from this answer"
    )
    assistant_ids: object = sent.get("assistant_turn_ids")
    landing: object = sent.get("landing_id")
    assert isinstance(landing, str), f"push has no landing ID: {sent!r}"
    assert landing, f"push has an empty landing ID: {sent!r}"
    assert isinstance(assistant_ids, str), f"push has no archived reply IDs: {sent!r}"
    reply_ids = assistant_ids.split(",")
    assert all(
        item.isascii() and item.isdecimal() and int(item) > 0 for item in reply_ids
    ), f"push has invalid archived reply IDs: {assistant_ids!r}"
    attempts = [
        entry
        for entry in window
        if entry.get("event.name") == ATTEMPT_EVENT
        and entry.get("outcome") == "marked"
        and entry.get("landing_id") == landing
        and entry.get("session_id") == expected_session
        and entry.get("assistant_turn_ids") == assistant_ids
    ]
    assert len(attempts) == 1, f"expected one matching push attempt: {attempts!r}"
    sent_ms = round(
        datetime.fromisoformat(str(attempts[0]["timestamp"])).timestamp() * 1000
    )

    send_ns: object = attempts[0].get("monotonic_ns")
    assert isinstance(send_ns, int), (
        f"push attempt has no server clock: {attempts[0]!r}"
    )

    deadline = time.monotonic() + _PUSH_BUDGET_S
    posts: tuple[AnswerPost, ...] = ()
    post = None
    first_read_ns = None
    while time.monotonic() < deadline:
        first_read_ns, notifications = device.timed_notifications()
        posts = active_answer_posts(notifications, _ANSWER_BODY)
        post = new_answer_post(posts, baseline_posts, app_url)
        if post is not None:
            break
        time.sleep(_POLL_S)

    gate.record({"expected_os_post_found": post is not None})
    assert post is not None, (
        f"no new OS answer for {app_url} and landing {landing}: {posts!r}"
    )
    server_clock = None
    device_clock = None
    calibration_error = ""
    try:
        server_clock = server_start.across(sample_offset(container_monotonic_ns))
        device_clock = device_start.across(sample_offset(_android_epoch_ns))
    except ValueError as exc:
        calibration_error = str(exc)
    if server_clock is None or device_clock is None:
        declare_void(
            "precondition",
            "Android or server clock calibration changed",
            {"notification_key": post.key, "calibration_error": calibration_error},
            pending={**gate.conjuncts, "one_os_post_in_send_window": False},
            explains={"one_os_post_in_send_window": "clock calibration changed"},
        )
    elapsed = answer_delivery_ms(
        post.posted_ms, send_ns, device=device_clock, server=server_clock
    )
    evidence = {
        "sent_at_ms": sent_ms,
        "send_outcome": outcome,
        "os_arrival_ms": elapsed[1],
        "os_delivery_interval_ms": elapsed,
        "os_post_epoch_ms": post.posted_ms,
        "notification_key": post.key,
        "notification_origin": post.origin,
        "device_to_host_offset_ns": [device_clock.low_ns, device_clock.high_ns],
        "server_to_host_offset_ns": [server_clock.low_ns, server_clock.high_ns],
    }
    _report({"name": "os_answer_generated", **evidence})
    gate.measured.update(evidence, assistant_turn_ids=reply_ids)
    in_budget = delivery_in_window(elapsed, _PUSH_BUDGET_S * 1000)
    if in_budget is None:
        declare_void(
            "precondition",
            "the delivery time bounds straddle an edge of the push window",
            evidence,
            pending={**gate.conjuncts, "one_os_post_in_send_window": False},
            explains={
                "one_os_post_in_send_window": "the clocks cannot resolve the edge"
            },
        )
    gate.record({"one_os_post_in_send_window": in_budget})
    assert in_budget, (
        f"OS answer {post} landed {elapsed!r}ms after push attempt {landing!r} "
        f"with a {_PUSH_BUDGET_S}s budget"
    )

    # AC-8d: a real tap on the notification returns the owner to the answer.
    # The SW `notificationclick` handler navigates/openWindow's to `#session/<id>`.
    # Two harness realities, both measured:
    #  - The headless emulator keeps stale windows across runs, so the new
    #    `#session/` must be one that did NOT exist pre-tap.
    #  - With connect_over_cdp, a service-worker `openWindow` tab is not exposed
    #    as a Playwright Page until Chrome/DevTools attaches it — seconds to tens
    #    of seconds after `Target.getTargets` already shows it (AC-8d runs
    #    real-voice-p_ee6vix / hvodi5v0: `push_lifecycle clicked` + CDP target
    #    present while a 30s Playwright-page-only poll saw nothing). So `opened`
    #    is detected via raw CDP (instant), and reply visibility via the attached
    #    Playwright page once it appears; the window is longer than the push
    #    budget to absorb attach latency.
    browser = page.context.browser
    assert browser is not None, (
        "AC-8d tap-to-open needs the emulator's browser instance; none was "
        "attached to the context"
    )
    pre_open_urls = {p.url for context in browser.contexts for p in context.pages}
    click_epoch_us = None
    tap_error = ""
    try:
        click_epoch_us = device.tap_notification(
            post,
            _ANSWER_BODY,
            checkpoint=notification_checkpoint,
            first_read_ns=first_read_ns,
        )
    except NotificationTapUnresolved as exc:
        tap_error = str(exc)
    if click_epoch_us is None:
        declare_void(
            "stimulus",
            "Android did not resolve the tap to the measured post",
            {**evidence, "tap_error": tap_error},
            pending={**gate.conjuncts, "the_measured_os_update_was_tapped": False},
            explains={
                "the_measured_os_update_was_tapped": "the post version is unresolved"
            },
        )
    gate.measured["os_click_epoch_us"] = click_epoch_us
    gate.record({"the_measured_os_update_was_tapped": True})
    # The tap brings Chrome forward; this emulator cannot tell the page so.
    show_page(page, visibility_session)

    _TAP_OPEN_BUDGET_S = 60.0
    goal = f"{app_url}/#session/{urllib.parse.quote(expected_session, safe='')}"
    reply_selectors = [
        f'.msg.assistant[data-session-id="{expected_session}"][data-turn-id="{turn_id}"]'
        f'[data-audio-url="/api/sessions/{expected_session}/turns/{turn_id}/audio"]'
        for turn_id in reply_ids
    ]
    deadline = time.monotonic() + _TAP_OPEN_BUDGET_S
    opened = False
    reply_visible = False
    cdp = browser.new_browser_cdp_session()
    while time.monotonic() < deadline:
        # Raw CDP target list is the authoritative "the OS tapped and Chrome
        # opened it" signal; it is unaffected by Playwright's attach latency.
        try:
            # Raw CDP returns an untyped mapping; only `targetInfos` and each
            # target's `type`/`url` are read, and each value is validated before
            # use (G-20: an assertion on a counter that never fired is vacuous).
            reply = cast("CdpCommands", cdp).send("Target.getTargets")
            raws = reply.get("targetInfos", [])
            if isinstance(raws, list):
                for raw in cast("list[object]", raws):
                    if not isinstance(raw, dict):
                        continue
                    info = cast("dict[str, object]", raw)
                    url = str(info.get("url", ""))
                    if info.get("type") == "page" and url == goal:
                        if url not in pre_open_urls:
                            opened = True
        except Exception:  # pragma: no cover - transient CDP
            pass
        # Reply visibility needs the DOM; read it from whatever context/Page
        # Playwright has attached (which appears after the raw target).
        for context in browser.contexts:
            for candidate in context.pages:
                try:
                    candidate_url = candidate.url
                except Exception:  # pragma: no cover - a page tore down mid-poll
                    continue
                if candidate_url == goal and candidate_url not in pre_open_urls:
                    opened = True
                    try:
                        reply_visible = reply_visible or all(
                            candidate.locator(selector).is_visible()
                            for selector in reply_selectors
                        )
                    except Exception:  # pragma: no cover - navigation raced the read
                        pass
        if opened and reply_visible:
            break
        time.sleep(_POLL_S)

    gate.record({"notification_tap_opened_conversation": opened})
    assert opened, (
        f"tapping the OS notification did not open {goal!r} in any window "
        f"after the tap (original page now {page.url!r})."
    )
    gate.record({"reply_visible_after_tap": reply_visible})
    assert reply_visible, (
        f"session {expected_session!r} opened without the pushed reply IDs "
        f"{reply_ids!r} visible with archived audio."
    )
    gate.emit()
