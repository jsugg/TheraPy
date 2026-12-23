"""A DOM-level lane for the client, without standing up the app.

The reproduction gate requires the client findings to be reproduced by tests,
and until now every client assertion ran through the full Playwright e2e suite
— the slowest lane we have, and the wrong instrument for a state machine. This
lane exists so a client defect can have a test that runs in milliseconds beside
the Python suite instead of a browser journey nobody runs locally.

**Not the e2e lane, despite also being Playwright.** No server, no app, no
WebRTC, no service worker, no navigation: one blank page, one file injected,
one `evaluate`. The known renderer flakiness is made of memory pressure across a
long journey suite, none of which is present here. What is shared with e2e is
the part worth keeping — a real DOM with real event semantics, rather than an
approximation of one.

**Node was rejected deliberately.** Every gate in this repo runs through `make`
against uv in Docker, and there is no `package.json`, no `node_modules` and no
`node` in the image. vitest/jsdom would add a second language toolchain, a
second lockfile and a second dependency-audit surface to a single-user privacy
app — to test the code jsdom approximates worst, since the connection and
recording findings are all
about real event and rendering behaviour.

The client makes this cheap: `ui/*.js` are IIFEs that attach to globals, with
no `import`/`export` anywhere, so a module loads from a plain `<script>` tag
with no bundler, resolver or origin.
"""

from __future__ import annotations

import json
import mimetypes
import warnings
from collections.abc import Callable, Generator
from itertools import count
from os import getenv
from time import monotonic_ns
from typing import Any, cast

import pytest
from playwright.sync_api import (
    Browser,
    BrowserContext,
    ConsoleMessage,
    Page,
    Route,
    sync_playwright,
)

from tests.suites.dom.capture_frame_clock_guard import (
    frame_guard_source,
)
from tests.suites.dom.capture_frame_clock_guard import (
    ordinary_frame_mapping_guard as ordinary_frame_mapping_guard,
)
from tests.suites.dom.capture_frame_clock_hosts import (
    frame_clock_host_bridge as frame_clock_host_bridge,
)
from tests.suites.dom.harness import (
    DEFAULT_API,
    HERE,
    ON_PURPOSE,
    ORIGIN,
    PIN_WORKLET_CAPTURE,
    AppHarness,
    CrashLedger,
    through_a_crashing_renderer,
    wait_for_client,
)
from tests.suites.dom.known_failures import expect_known_failures
from tests.suites.dom.ramp_microphone import (
    RAMP_MICROPHONE,
    SPEAK_AT_EVERY_PRESS,
    void_a_lost_block,
)
from tests.utils import current_chrome
from tests.utils.deadline import observed_deadline
from tests.utils.type_contracts import MarkerRequest

STATIC = HERE.parents[2] / "src" / "therapy" / "server" / "static"

# Files whose assertions are sample-exact across Chromium's real-time
# cross-context MediaStream path. That path pads a 10 ms chunk of silence when
# its render thread is starved, so these run serially after the parallel lane
# (`realtime_audio`, see `make test`): in-suite under `-n 4` they failed in about
# half of host halves (`bad_inserts: ['160@11936']`, a monitor diverging on an
# inserted zero), and 40 isolated runs of the same tests under CPU saturation,
# memory pressure and concurrent audio loops never did.
_REALTIME_AUDIO_FILES = frozenset(
    {
        "test_a_stalled_source_is_witnessed_in_the_browser.py",
        "test_ac1_monitor_release.py",
        "test_eager_connection_does_not_wait_for_microphone.py",
        "test_exact_capture_source_boundary.py",
        "test_native_capture_source_probe.py",
        "test_native_media_trace_projection_browser.py",
        "test_native_media_trace_schema.py",
        "test_mstp_startup_extension.py",
        "test_rtc_startup_capture_discriminator.py",
        "test_track_enable_preserves_capture_timeline.py",
        # A starved capture drops audio, and the page then holds the turn back.
        "test_a_re_press_while_a_turn_is_stopping_keeps_both_whole.py",
        "test_a_stop_is_placed_from_data_unless_the_microphone_stops_delivering.py",
        "test_capture_boundary_publication.py",
        "test_capture_navigation_input_prefix.py",
        "test_capture_replacement_input.py",
        "test_capture_v62_a_composer_draft.py",
        "test_capture_v62_a_release_then_a_hide_on_the_app_page.py",
        "test_capture_v62_a_released_turn_drains_only_on_proof.py",
        "test_hands_free_never_leaks_live_rtp.py",
        "test_mstp_capture_backend.py",
        "test_sender_attach_is_deferred_during_capture.py",
        "test_v61_keyboard_release.py",
        "test_v62_a_press_just_after_a_stop_keeps_both_whole.py",
        "test_v62_quick_repress.py",
        "test_voice_capture_arming.py",
        "test_voice_modes_use_the_acked_path.py",
        "test_voice_turn_delivery.py",
        "test_voice_turn_terminal_disposition.py",
        # Limits of a few milliseconds past a timer, and of one second for WebKit's launch screen.
        "test_capture_v62_hide_timer_edges.py",
        "test_launch_pending.py",
    }
)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Generator[None, object, object]:
    """A sound test that fails is void when an independent consumer shows the runner lost its input."""
    try:
        return (yield)
    except Exception as error:
        failure = error
    fixtures = cast("dict[str, object]", getattr(item, "funcargs", {})).values()
    app = next((value for value in fixtures if isinstance(value, AppHarness)), None)
    if app is not None:
        try:
            void_a_lost_block(app, failure)
        except AssertionError as red:
            raise red from failure
    raise failure


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Mark real-time audio files and skip processor tests in the worklet lane."""
    expect_known_failures(item for item in items if item.path.parent == HERE)
    worklet_pinned = bool(getenv("THERAPY_DOM_CAPTURE_WORKLET"))
    for item in items:
        if item.path.parent != HERE:
            continue
        if item.path.name in _REALTIME_AUDIO_FILES:
            item.add_marker(pytest.mark.realtime_audio)
        mstp = item.get_closest_marker("mstp") if worklet_pinned else None
        if mstp is None:
            continue
        reason = "requires the track processor (mstp). This lane pins the render worklet"
        if mstp.kwargs.get("worklet_twin"):
            name, _, parameter_id = item.nodeid.rpartition("[")
            parameters = parameter_id.removesuffix("]").split("-")
            parameters[parameters.index("mstp")] = "worklet"
            twin = f"{name}[{'-'.join(parameters)}]"
            reason += f". Worklet twin is {twin}"
        item.add_marker(pytest.mark.skip(reason=reason))


# Counting, and refusing only when a test asks: the real `getUserMedia` still
# runs and still returns Chromium's fake device otherwise, so the client's media
# path is unchanged. An init script rather than a per-page `evaluate` because
# both have to survive `reopen()`, which is a navigation and would wipe anything
# page-local.
# Headless Chromium cannot show a notification, so it hard-denies the permission:
# `Notification.permission` reads `"denied"` from the first paint and stays there
# through `new_context(permissions=["notifications"])` and through an explicit
# `grant_permissions(..., origin=...)` — both measured, both still denied. A real
# browser at a real origin answers `"default"` until somebody is asked, and the
# app reads that value to decide whether push is blocked, so an uncorrected lane
# paints every page as if the owner had refused. This restores the answer the
# browser would give rather than inventing one; the property stays configurable so
# a test about the refused state can still define it back to `"denied"`, and the
# real value is what the T1 tier measures against real Chrome.
NOBODY_HAS_BEEN_ASKED_ABOUT_NOTIFICATIONS = """
if (typeof Notification !== "undefined") {
  Object.defineProperty(Notification, "permission", {
    configurable: true,
    get: () => "default",
  });
}
"""

INSTRUMENT_MICROPHONE = """
window.__micAsks = 0;
window.__micRefusal = null;
const media = navigator.mediaDevices;
if (media) {
  const real = media.getUserMedia.bind(media);
  media.getUserMedia = (...args) => {
    window.__micAsks += 1;
    if (window.__micRefusal) {
      return Promise.reject(
        new DOMException("refused by the dom lane", window.__micRefusal),
      );
    }
    return real(...args);
  };
}
// A refused microphone the browser would name as a denial reads as denied from
// the permission too — otherwise the lane simulates the impossible: a device
// saying "no" while the OS reports it granted. A device merely in use stays
// granted, which is exactly what separates "allow it" from "something's using
// it". Without this the client cannot tell a real refusal from a busy device.
const permissions = navigator.permissions;
if (permissions && permissions.query) {
  const realQuery = permissions.query.bind(permissions);
  permissions.query = (descriptor) => {
    if (descriptor && descriptor.name === "microphone" && window.__micRefusal) {
      const denied = ["NotAllowedError", "SecurityError"].includes(window.__micRefusal);
      return Promise.resolve({ state: denied ? "denied" : "granted", onchange: null });
    }
    return realQuery(descriptor);
  };
}
"""


#: How long a test in this lane may take before it is worth looking at.
#:
#: **Currently watched, not enforced** — see `observe_deadline`. A test here
#: opens one page against a routed origin with no server and no navigation, so
#: the only wall clock it should spend is a page open and a handful of
#: `wait_for_function` calls. The e2e lane's 420s ceiling is sized for a real
#: browser downloading a real model over a real network and is meaningless here:
#: it would let a wedged `wait_for_function` sit for seven minutes.
#:
#: Set above `_CRASH_REGISTERS_WITHIN_S` with room to spare, so a test that
#: legitimately kills a renderer and waits out the crash-registration window is
#: not reported for doing exactly what it was written to do.
#:
#: The enforced ceiling replaces this one and comes from the distribution this
#: one measures, set above the observed p100 rather than at it.
_OBSERVED_DEADLINE_S = 30.0

#: Watched around all 340 tests in this lane, none of which had any limit of
#: their own. Declared here rather than at the root so the number can be the
#: lane's: what counts as too long is a statement about what the lane does.
dom_test_deadline = pytest.fixture(autouse=True, name="dom_test_deadline")(
    observed_deadline(_OBSERVED_DEADLINE_S)
)


@pytest.fixture(scope="module")
def dom_browser() -> Generator[Browser]:
    """One Chromium per test file. Pages are cheap; browsers are not.

    **Module scope, not session scope, and this is load-bearing.** Playwright's
    *sync* API drives its driver from a running asyncio loop in this thread, and
    `sync_playwright()` holds that loop open for the life of the fixture. Any
    sync test that then calls `asyncio.run()` — this suite has many — dies with
    `RuntimeError: asyncio.run() cannot be called from a running event loop`.
    Session scope tears down at the *end of the run*, so one dom test poisoned
    every sync test that followed it: measured at **88 failures across
    integration and unit**, none of them in this lane and none of them a real
    defect.

    Module scope is finalized when pytest leaves the file, so the loop is gone
    before the next module is set up. The cost is one launch per dom file
    (~1 s), which is the right trade: it scales with files rather than tests,
    and it cannot leak into the rest of the suite.
    """
    with sync_playwright() as play:
        browser = play.chromium.launch(
            **cast(dict[str, Any], current_chrome.launch_options()),
            args=[
                # A synthetic microphone, granted without a prompt, so the
                # client's real `getUserMedia` path runs instead of a stub of
                # it. Harmless for the module-in-a-blank-page tests.
                "--use-fake-device-for-media-stream",
                "--use-fake-ui-for-media-stream",
                # Reply audio autoplays in the app; without this the client
                # would log a playback failure that says nothing about the test.
                # THERAPY_DOM_AUTOPLAY_POLICY runs a file under a real browser's
                # policy (`document-user-activation-required`).
                "--autoplay-policy="
                + getenv("THERAPY_DOM_AUTOPLAY_POLICY", "no-user-gesture-required"),
                # Chromium's audio service, out of process, answers the THIRD
                # `getUserMedia` of a page in 10.12-10.19 s — measured over 15
                # samples, a 70 ms band, so a fixed timeout below the page
                # rather than contention. Two connects and a retry is an
                # ordinary shape for these tests, and the stall is longer than
                # any wait in the lane. Measured here on 2026-08-09, same
                # machine, same session, one argument apart: 15/70 failures
                # without this, 0/70 with it (Fisher p ~ 4e-6).
                # `--audio-service-quit-timeout-ms=-1` was measured too, because
                # keeping the service out of process is closer to a shipped
                # browser: 10/70, same 10.17 s. So it is not the service idling
                # out, and in-process is the argument that actually works.
                "--disable-features=AudioServiceOutOfProcess",
                # Render through a fake output stream instead of the host's
                # speaker via coreaudiod, which every worker's browser shares.
                # Under load coreaudiod stopped starting IO for all clients at
                # once (`_StartIO(): Start failed`, ~115/min for the rest of the
                # run, 2026-10-12) and 131 tests across all four workers timed
                # out on audio-gated waits. Input was already the fake device;
                # WebAudio still renders on the fake stream's clock.
                "--disable-audio-output",
            ],
        )
        try:
            current_chrome.confirm(browser)
            yield browser
        finally:
            browser.close()


@pytest.fixture
def load_ui(dom_browser: Browser) -> Generator[Callable[..., Page]]:
    """Load named `static/` scripts into a fresh blank page, in order.

    Fresh per test: these modules keep state in closures (`dates.js` holds a
    timezone), so a shared page would leak one test's setup into the next and
    the failure would surface somewhere else entirely.

    Paths are relative to `static/`, and a missing file fails here rather than
    as an `undefined is not a function` twenty lines into a test.
    """
    page = dom_browser.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))

    def load(*scripts: str, html: str = "") -> Page:
        page.set_content(html or "<!doctype html><title>dom lane</title>")
        for script in scripts:
            path = STATIC / script
            assert path.is_file(), f"no such client script: {script}"
            page.add_script_tag(path=str(path))
        # An IIFE that throws leaves the global unset, and every later
        # assertion then fails on a symptom rather than on the cause.
        assert not errors, f"{scripts} raised while loading: {errors}"
        return page

    try:
        yield load
    finally:
        page.close()


#: The hands-free VAD's runtime and model. Synthetic tones open hands-free turns in most dom tests,
#: and Silero rightly hears no speech in them, so those tests get the fallback the product takes
#: when the VAD cannot load: the energy detector. `neural_vad` tests get the real files.
VAD_ASSETS = "vendor/vad/"


def _serves_vad(request: pytest.FixtureRequest) -> bool:
    return cast(MarkerRequest, request).node.get_closest_marker("neural_vad") is not None


@pytest.fixture
def static_page(dom_browser: Browser, request: pytest.FixtureRequest) -> Generator[Page]:
    """A blank page on the lane's origin that serves `static/`, without the client.

    For the ES modules (`mic-capture-*.js`): they need an origin to `import` from
    and to start a module Worker on, but nothing of the app's boot. Pageerrors
    fail the test at teardown, as in `load_ui`.
    """

    serves_vad = _serves_vad(request)

    def serve(route: Route) -> None:
        path = route.request.url.split("localhost", 1)[-1].split("?", 1)[0].lstrip("/")
        if path.startswith(VAD_ASSETS) and not serves_vad:
            route.fulfill(status=404, content_type="text/plain", body="the dom lane withholds the VAD")
            return
        target = STATIC / path
        if path and target.is_file() and STATIC in target.resolve().parents:
            route.fulfill(
                status=200,
                content_type=mimetypes.guess_type(target.name)[0] or "text/plain",
                body=frame_guard_source(target, target.read_bytes()),
            )
            return
        route.fulfill(
            status=200,
            content_type="text/html",
            body="<!doctype html><title>dom lane modules</title>",
        )

    context = dom_browser.new_context()
    context.route("**/*", serve)
    page = context.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.goto(ORIGIN)
    try:
        yield page
        assert not errors, f"the module page raised: {errors}"
    finally:
        context.close()


@pytest.fixture
def v61_shell(monkeypatch: pytest.MonkeyPatch) -> None:
    """Serve the client old tabs still run, whatever lane this is. Requested by `usefixtures`."""
    monkeypatch.setenv("THERAPY_DOM_CAPTURE_V61", "1")


@pytest.fixture
def speaking_microphone(app: AppHarness) -> None:
    """Speak a ramp into every press. Requested by `usefixtures`.

    Chromium's fake microphone beeps once a second, and nothing else can tell what it delivered.
    """
    app.page.add_init_script(RAMP_MICROPHONE)
    app.page.add_init_script(SPEAK_AT_EVERY_PRESS)
    app.reopen()


@pytest.fixture(scope="session")
def renderer_crash_ledger() -> CrashLedger:
    """The one crash ledger this session counts into. See `CrashLedger`.

    Under `-n 4 --dist loadfile` each xdist worker is its own process and so runs
    its own session: four ledgers, four gates, each gating the loads it saw. That
    is what the module global did too, and it is the right split — a worker that
    meets a dead renderer should redden without waiting on the other three.
    """
    return CrashLedger()


def _open_once_counting_crashes(
    ledger: CrashLedger,
    open_client: Callable[[], tuple[BrowserContext, Page, list[str]]],
) -> tuple[BrowserContext, Page, list[str]]:
    """Open the client for the first time, counting a crash rather than absorbing it."""
    return through_a_crashing_renderer(
        ledger, "fixture open", "loading the client", open_client
    )


@pytest.fixture
def app(
    dom_browser: Browser,
    request: pytest.FixtureRequest,
    renderer_crash_ledger: CrashLedger,
) -> Generator[AppHarness]:
    """The client running against a routed origin, with no server anywhere.

    Every request is answered from this process: `static/` comes off disk so the
    code under test is the shipped code, and `/api/*` comes from `DEFAULT_API`,
    which a test can rewrite through `app.api` before the call that reads it.

    Chromium's fake capture device stands in for a microphone, so `getUserMedia`
    is the browser's own and resolves a real `MediaStream`. The peer connection
    is the one thing replaced (see `fake_webrtc.js`), because its states are the
    input these tests exist to supply.
    """
    api: dict[str, dict[str, object]] = dict(DEFAULT_API)
    hung: set[str] = set()
    broken: dict[str, int] = {}
    first_answers: dict[str, dict[str, object]] = {}
    held: dict[str, list[Route]] = {}
    posted: list[str] = []
    posted_bodies: list[str] = []
    telemetry_bodies: list[str] = []
    console_messages: list[dict[str, object]] = []
    console_dropped = 0

    def record_console(message: ConsoleMessage) -> None:
        nonlocal console_dropped
        if message.type not in {"warning", "error"}:
            return
        if len(console_messages) >= 128:
            console_dropped += 1
            return
        console_messages.append(
            {
                "type": message.type,
                "text": message.text,
                "monotonic_ns": monotonic_ns(),
            }
        )

    # Trickled ICE candidates the client POSTs after the offer, each carrying the
    # candidate that the non-trickle description used to fold into the offer SDP.
    candidate_bodies: list[str] = []
    offers = count(1)
    serves_vad = _serves_vad(request)

    def handle(route: Route) -> None:
        # WebKit forwards in-page `blob:` worklet URLs into `**/*` route handlers;
        # Chromium resolves them locally, so let them pass through here too.
        if route.request.url.startswith("blob:"):
            route.continue_()
            return
        url = route.request.url.split("localhost", 1)[-1]
        path = url.split("?", 1)[0].lstrip("/")
        endpoint = f"/{path}"
        if endpoint == "/api/offer":
            posted.append(url)
            # The candidates the client actually posted live in the SDP body,
            # not the URL, and non-trickle means this is the one description the
            # server ever sees — so whether a late relay made the cut is only
            # observable here.
            posted_bodies.append(route.request.post_data or "")
        elif endpoint == "/api/voice/candidate":
            # Under trickle the relay no longer rides inside the offer SDP; it
            # arrives on this wire instead, so the one-sided-TURN reachability
            # that used to be observable in `offer_sdps` is observable here.
            candidate_bodies.append(route.request.post_data or "")
        elif endpoint == "/api/telemetry/client":
            telemetry_bodies.append(route.request.post_data or "")
        if endpoint in broken:
            route.fulfill(
                status=broken[endpoint],
                content_type="application/json",
                body=json.dumps({"detail": "the dom lane broke this endpoint"}),
            )
            return
        if endpoint in first_answers:
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps(first_answers.pop(endpoint)),
            )
            return
        if endpoint in hung:
            # Answered by nobody, for as long as the client will wait. Kept so
            # a test can answer it late (`answer_held`) and so teardown can
            # release it: a route still pending when its context goes away
            # surfaces as a cancelled task from inside Playwright, which reads
            # like a suite failure and is only bookkeeping.
            held.setdefault(endpoint, []).append(route)
            return
        if endpoint in api:
            body = api[endpoint]
            # A real server mints a peer id per offer. Reusing one would let a
            # test about a replaced peer pass while comparing a value to itself.
            if endpoint == "/api/offer":
                body = {**body, "pc_id": f"test-pc-{next(offers)}"}
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps(body),
            )
            return
        if (
            endpoint.startswith("/api/sessions/")
            and endpoint.count("/") == 3
            and route.request.method == "GET"
        ):
            # What the server says of a conversation it has no row for.
            route.fulfill(
                status=404,
                content_type="application/json",
                body=json.dumps({"detail": "Session not found"}),
            )
            return
        if path.startswith(VAD_ASSETS) and not serves_vad:
            route.fulfill(status=404, content_type="text/plain", body="the dom lane withholds the VAD")
            return
        target = STATIC / (path or "index.html")
        if target.is_file() and STATIC in target.resolve().parents:
            body = cast(bytes, frame_guard_source(target, target.read_bytes()))
            if target.name == "index.html" and getenv("THERAPY_DOM_CAPTURE_V61"):
                # The shell an old tab still runs: the v61 client, until those tabs reload.
                for asset in (b"i18n.js", b"turn.js"):
                    body = body.replace(b'src="/capture-v62/' + asset, b'src="/ui/' + asset)
                body = body.replace(
                    b'<script src="/ui/cues.js"></script>',
                    b'<script src="/ui/voice-dock.js"></script>\n  <script src="/ui/cues.js"></script>',
                )
                body = body.replace(
                    b'<script type="module" src="/capture-v62/bootstrap.js"></script>',
                    b'<script src="/mic-capture-clock.js"></script>\n  <script src="/app.js"></script>',
                )
            route.fulfill(
                status=200,
                content_type=mimetypes.guess_type(target.name)[0] or "text/plain",
                body=body,
            )
            return
        # A 404 for an asset the page really wants is a fixture bug, and a
        # silent empty body would surface it much further from the cause.
        route.fulfill(
            status=404, content_type="text/plain", body=f"no such file: {path}"
        )

    frozen = (
        cast(MarkerRequest, request).node.get_closest_marker("fake_clock") is not None
    )
    expose_native_rtc = (
        cast(MarkerRequest, request).node.get_closest_marker("ac1_native_rtc")
        is not None
    )

    def instrumented_page(context: BrowserContext, errors: list[str]) -> Page:
        """A page wired to report into `errors`, ready to be navigated once.

        Everything here has to happen BEFORE the first `goto`, which is why it
        is one function rather than a few lines inside the opener: `reopen`'s
        crash recovery builds a replacement page and would otherwise have to
        repeat it, and a second copy of "what a page needs before navigating" is
        a copy that will drift. `errors` is passed in rather than created here so
        a replacement page keeps reporting into the same list the fixture asserts
        on at teardown — a fresh list would quietly stop that assertion working.
        """
        page = context.new_page()
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on("console", record_console)
        # Before the first navigation, or the page's own scripts capture the
        # real timers on the way in and the test can never move them.
        if frozen:
            # NOTE (2026-08-03): `install()` alone leaves the clock advancing
            # with real time — only `fast_forward` jumps it — so a test's page
            # timeline is what it advances PLUS whatever wall time its helpers
            # spend blocking. That is not what this marker promises, and it has
            # already produced one false red (a 1 s advance that reached 3040 ms
            # and read a 3000 ms grace as violated).
            #
            # Pausing it was TRIED and REVERTED the same day. `install()` +
            # `pause_at()` fixed that test (3/3) but took the lane from 7 failures
            # to 29, because ~20 tests reach their awaited state through helpers
            # that need a timer to fire — `_send_a_turn`, `_i_speak_one_message`
            # and friends all hang with the clock frozen. Freezing time is
            # therefore not a drop-in: those helpers must advance the clock
            # themselves first. See VERIFICATION.md, "fake_clock pause REVERTED".
            page.clock.install()
        # The worklet producer every browser without a usable track processor gets
        # (Firefox, Safari, Android, older Chromium), for a lane run as one of them.
        if getenv("THERAPY_DOM_CAPTURE_WORKLET"):
            page.add_init_script(PIN_WORKLET_CAPTURE)
        return page

    def open_client() -> tuple[BrowserContext, Page, list[str]]:
        # The client is a phone-first PWA, so the harness renders the phone it is
        # built for: a test sees the shipped mobile layout unless it widens the
        # viewport itself. Desktop behaviour is opted into (see test_desktop_layout).
        context = dom_browser.new_context(
            permissions=[] if dom_browser.browser_type.name == "webkit" else ["microphone"],
            viewport={"width": 390, "height": 844},
        )
        context.route("**/*", handle)
        fake_rtc = HERE / "fake_webrtc.js"
        if expose_native_rtc:
            context.add_init_script(
                "window.__AC1_NATIVE_RTC_OPT_IN = true;\n"
                + fake_rtc.read_text(encoding="utf-8")
            )
        else:
            context.add_init_script(path=str(fake_rtc))
        context.add_init_script(INSTRUMENT_MICROPHONE)
        context.add_init_script(NOBODY_HAS_BEEN_ASKED_ABOUT_NOTIFICATIONS)
        errors: list[str] = []
        page = instrumented_page(context, errors)
        page.goto(ORIGIN)
        wait_for_client(page)
        return context, page, errors

    context, page, errors = _open_once_counting_crashes(
        renderer_crash_ledger, open_client
    )
    assert not errors, f"the client raised while loading: {errors}"

    try:
        yield AppHarness(
            page,
            api,
            hung,
            held,
            broken,
            posted,
            posted_bodies,
            telemetry_bodies,
            first_answers,
            candidate_bodies,
            lambda: instrumented_page(context, errors),
            renderer_crash_ledger,
            console_messages,
        )
    finally:
        hung.clear()
        first_answers.clear()
        for waiting in held.values():
            for route in waiting:
                route.abort()
        held.clear()
        # Reported at the end too: a handler that throws mid-test leaves the
        # client in a state the assertions may still happen to like.
        context.close()
        if console_messages or console_dropped:
            print(
                "DOM_CONSOLE_DIAGNOSTICS "
                + json.dumps(
                    {
                        "messages": console_messages,
                        "dropped": console_dropped,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        assert not errors, f"the client raised during the test: {errors}"


# Named without the leading underscore because an autouse fixture is reached by
# pytest's collection rather than by any caller, and a private name reads to a
# type checker as dead code.
@pytest.fixture(scope="session", autouse=True)
def no_renderer_died_that_this_suite_did_not_kill(
    renderer_crash_ledger: CrashLedger,
) -> Generator[None]:
    """Report every page open, and fail on any crash the suite did not cause.

    This used to be a ceiling — 30% of loads, sized against the container's
    measured 7-15% band. The lane left that container on 2026-08-07 and has
    measured 0 crashed loads in 672 host loads since, which left the ceiling
    enforced only where it could not fail: at a true rate of 0, the only thing
    that trips 30% is a catastrophe the 300 tests would redden on anyway.

    So the line moved to where the evidence puts it. On this host a renderer
    that dies is not weather, it is a client defect, and one is enough to say
    so. There is no budget to spend and no rate to interpret.

    **What is gated, and what is only reported.** Gated: any crashed load at a
    site other than `ON_PURPOSE`. Reported: everything, every run, green or
    not — per-load and per-attempt counts split by site. The report is the
    tripwire that outlived the crash. Put a browser back in a container that
    kills renderers and these rows fill up at ~7-15% immediately, instead of
    being quietly absorbed by a retry as they were for two days.

    This will also fire on a single crash in a one-test run, and that is the
    intended reading rather than a false red: with the rate at 0, one crash is
    not a sample too small to judge, it is the event itself.
    """
    yield
    counted = renderer_crash_ledger.sites
    if not counted:
        return
    measured = [c for site, c in counted.items() if site != ON_PURPOSE]
    loads = sum(c.loads for c in measured)
    crashed_loads = sum(c.crashed_loads for c in measured)
    on_purpose = sum(c.loads for site, c in counted.items() if site == ON_PURPOSE)
    rate = crashed_loads / loads if loads else 0.0
    headline = (
        f"renderer crashes at page open: {crashed_loads}/{loads} loads "
        f"({rate:.1%}); this host lane has measured 0, so any crash here is a "
        f"failure rather than a budget"
        + (
            f"; {on_purpose} load(s) crashed on purpose and are excluded"
            if on_purpose
            else ""
        )
    )
    summary = "\n".join(
        [headline, *(c.line(site) for site, c in sorted(counted.items()))]
    )
    warnings.warn(summary, stacklevel=1)
    assert not crashed_loads, (
        f"a renderer died that no test killed. On this host that is the client, "
        f"not the environment — unless a browser has been put back somewhere "
        f"that kills them, in which case the rows below will say ~7-15% and the "
        f"lane, not the client, is what to fix — {summary}"
    )
