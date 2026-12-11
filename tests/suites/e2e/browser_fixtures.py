"""Importable browser fixtures, phase guards, and their shared e2e state."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import time
import wave
from collections.abc import Callable, Generator, Iterator, Mapping
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO, cast

import pytest
from _pytest.capture import CaptureManager
from playwright.sync_api import sync_playwright

from tests.scripts.e2e_process_state import PHASE_DEADLINE_S, publish_deadline
from tests.suites.e2e.spoken import SPOKEN_SENTENCE_WAV
from tests.utils.deadline import configure_terminal_deadline_output, fail_after
from tests.utils.isolated_server import _SCRATCH_ROOT, _serve_isolated
from tests.utils.page_waits import BROWSER_COMMAND_TIMEOUT_S
from tests.utils.production_lanes import LANE_VOICE_WORKERS
from tests.utils.push_correlation import (
    require_reconciled_push_origin,
    retire_owned_push_subscriptions,
)
from tests.utils.type_contracts import MarkerRequest
from therapy.voice.workers.settings import VOICE_WORKERS_ENV

if TYPE_CHECKING:
    from playwright.sync_api import Browser, BrowserContext, Page, Playwright


#: How long any one test in this lane may take before it counts as hung.
#:
#: Deliberately far above anything a test here spends on purpose — the slowest
#: waits for a real server to read three models off disk, and the first run on
#: a machine downloads one of them. This is not a performance budget; the
#: budgets that say what the owner would sit through live inside the tests. It
#: is the difference between "this took too long" and "this was never going to
#: finish", and only the second one is worth an hour of somebody's afternoon.
_TEST_DEADLINE_S = PHASE_DEADLINE_S
# This node contains a required 60-second hidden dwell plus the legal detached
# answer and push windows.  The larger value is a hang ceiling, not timing relief.
_FIELD_SESSION_DEADLINE_S = 720.0
_push_server_origins: dict[str, str] = {}


def track_push_server(name: str, server: Generator[str]) -> Iterator[str]:
    """Keep the origin visible to the setup guard while pytest caches the server."""
    with closing(server):
        for origin in server:
            _push_server_origins[name] = origin
            try:
                yield origin
            finally:
                del _push_server_origins[name]


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    """Block all consumers of a quarantined server before their fixtures run."""
    publish_deadline(_TEST_DEADLINE_S + BROWSER_COMMAND_TIMEOUT_S, f"{item.nodeid} (setup)")
    if isinstance(item, pytest.Function):
        for name in item.fixturenames:
            if name in _push_server_origins:
                require_reconciled_push_origin(_push_server_origins[name])


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_call(item: pytest.Item) -> Generator[None, None, None]:
    """Fail a hung call where it happened, without re-raising in teardown.

    A wait longer than the ceiling (a carrier's H7, a reply's observation) declares
    its own bound (`declared_wait`); the ceiling counts the time outside such waits.
    """
    if item.get_closest_marker("field_session") is not None:
        ceiling = _FIELD_SESSION_DEADLINE_S
    else:
        ceiling = _TEST_DEADLINE_S
    # Allow one Playwright cancellation handoff in each of call and teardown.
    publish_deadline(ceiling + 2 * BROWSER_COMMAND_TIMEOUT_S, f"{item.nodeid} (call)")
    try:
        with fail_after(ceiling, f"{item.name} (call phase) to finish"):
            yield
    finally:
        publish_deadline(BROWSER_COMMAND_TIMEOUT_S, f"{item.nodeid} (reporting/teardown)")


@pytest.hookimpl(wrapper=True)
def pytest_fixture_setup(
    fixturedef: pytest.FixtureDef[object], request: pytest.FixtureRequest
) -> Generator[None, object, object]:
    """Bound browser fixture setup without shortening isolated-server startup."""
    name = fixturedef.argname
    if name in {"browser", "context", "page", "voice_ctx", "lifecycle_fault_pages", "backgrounded_hold"} or name.endswith("_page"):
        # The lane's hang ceiling covers a fixture's driver startup and sequential commands.
        node = cast(MarkerRequest, request).node
        with fail_after(_TEST_DEADLINE_S, f"{node.name} (setup phase): {name}"):
            return (yield)
    return (yield)


@pytest.fixture(scope="session")
def playwright() -> Iterator[Playwright]:
    """Own driver startup; the session node cannot see this directory's hooks."""
    # Driver initialization participates in the browser fixture setup envelope.
    with fail_after(_TEST_DEADLINE_S, "Playwright driver startup (setup phase)"):
        driver = sync_playwright().start()
    try:
        yield driver
    finally:
        # Session shutdown must also be guarded when pytest finalizes it outside an item.
        with fail_after(_TEST_DEADLINE_S, "Playwright driver shutdown (teardown phase)"):
            driver.stop()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_teardown(item: pytest.Item) -> Generator[None, None, None]:
    """Bound actual fixture finalizers independently of the consumed call alarm."""
    # Use the lane's hang ceiling for finalizers, which can close multiple browsers.
    with fail_after(_TEST_DEADLINE_S, f"{item.name} (teardown phase) to finish"):
        yield


@pytest.fixture(scope="session")
def browser(launch_browser: Callable[[], Browser]) -> Iterator[Browser]:
    """Bound the plugin's session browser without overriding its launch options."""
    # The setup envelope is outside Playwright's own launch timeout.
    with fail_after(_TEST_DEADLINE_S, "Playwright browser launch (setup phase)"):
        instance = launch_browser()
    try:
        yield instance
    finally:
        # Browser close can run after pytest's item teardown hook.
        with fail_after(_TEST_DEADLINE_S, "Playwright browser shutdown (teardown phase)"):
            instance.close()


# Browser console persistence, per test, per run. DevTools hides console.info by
# default, and those info lines (peer state, recovery decisions) are the
# client's side of the RCA story. One file per test keeps each red test's trace
# self-contained and followable; one directory per run keeps a re-run's trace
# from overwriting the attempt you are actually debugging.
_BROWSER_CONSOLE_DIR = _SCRATCH_ROOT / "browser-console"

#: Nodeids carry `/`, `::`, `[`, `]`, `=`, commas from parametrization — none of
#: which survive a filename. Collapse the unsafe runs and append a short digest so
#: two parametrized variants that sanitize identically still get distinct files.
_UNSAFE_FILENAME = re.compile(r"[^A-Za-z0-9._-]")

#: One id per `pytest` invocation, shared by every xdist worker so all of them
#: drop into the same run directory. The controller stamps it into
#: `config.workerinput`; workers read it back. A fresh id each invocation is what
#: stops run N+1 from clobbering run N when you re-run to chase a flake.
_run_id: str | None = None


def _make_run_stamp() -> str:
    # Sortable and unique within and across invocations: second-resolution wall
    # time plus the sub-second remainder, so two invocations in the same second
    # still separate into distinct run directories.
    return time.strftime("%Y%m%d-%H%M%S") + f"-{time.time_ns() % 1_000_000:06d}"


def pytest_configure(config: pytest.Config) -> None:
    def reveal_terminal() -> None:
        capture = config.pluginmanager.getplugin("capturemanager")
        if isinstance(capture, CaptureManager):
            capture.suspend_global_capture(in_=False)

    configure_terminal_deadline_output(reveal_terminal)
    # Establish the run id before any test runs. Under xdist the controller
    # stamps it and pushes it to each worker through `pytest_configure_node`
    # (xdist ships `node.workerinput` to the worker as `config.workerinput`), so
    # every process drops into the same run directory. A fresh id each
    # invocation is what stops run N+1 from clobbering run N's logs when you
    # re-run to chase a flake. The controller's own `config` has no
    # `workerinput`, so the value is only ever read back on workers.
    global _run_id
    workerinput = getattr(config, "workerinput", None)
    if workerinput is not None and "browser_console_run_id" in workerinput:
        _run_id = workerinput["browser_console_run_id"]
    else:
        _run_id = _make_run_stamp()


def pytest_configure_node(node: Any) -> None:
    # xdist controller hook, called per worker before it starts. Inject the run
    # id into the dict xdist sends to the worker as `config.workerinput`, so the
    # worker's `pytest_configure` finds it and writes to the same directory.
    global _run_id
    if _run_id is None:
        _run_id = _make_run_stamp()
    node.workerinput["browser_console_run_id"] = _run_id


def _console_log_path(nodeid: str) -> Path:
    # Truncate the human-friendly stem: a deeply-parametrized nodeid can exceed
    # the 255-byte filename limit, and the digest alone already makes the file
    # unique, so the stem is only there to be readable.
    safe = _UNSAFE_FILENAME.sub("_", nodeid)[:200]
    digest = hashlib.sha1(nodeid.encode("utf-8")).hexdigest()[:8]
    run_id = _run_id or _make_run_stamp()
    return _BROWSER_CONSOLE_DIR / run_id / f"{safe}_{digest}.log"


#: How much of the browser's own console a failing test gets to show.
#:
#: Bounded because a test that talks for two minutes before it fails can log
#: thousands of lines, and the useful ones are always at the end.
_CONSOLE_TAIL_LINES = 400


@pytest.fixture(autouse=True)
def browser_console(request: pytest.FixtureRequest) -> Iterator[None]:
    """Persist the browser's console per test and per run, and show its tail on failure.

    `server.log` cannot answer a question about the client. It holds this
    server's `emit_event` records, so it says what the server was asked to do
    and nothing about who asked or why — a run that negotiated twice looks
    exactly like a run that negotiated once plus a line nobody can attribute.
    The client is the only witness to its own decisions: which connect attempt
    failed and at what stage, when the relay candidate arrived, when a peer
    changed state, whether a second conversation was started deliberately or by
    a recovery. All of that is `console` output, and until now this lane threw
    every line of it away.

    Saved to `.e2e-tmp/browser-console/<run>/<test>.log` rather than printed
    only: a red test's trace is then self-contained and a re-run lands in a
    fresh `<run>` directory instead of overwriting the attempt you are
    debugging. The tail is still printed whenever the test logged, so a red
    test arrives with its client-side story attached.
    """
    # `speaking_page` (and every other fixture here) yields a plain Page from its
    # own context, so the literal-`page` check misses them — and those are the
    # tests whose client decisions this fixture exists to witness. Every fixture
    # argument is resolved and any Page among them gets wired.
    pages: list[Page] = []
    started = time.monotonic()
    for name in request.fixturenames:
        try:
            value = request.getfixturevalue(name)
        except Exception:
            continue
        if type(value).__name__ == "Page" and hasattr(value, "on"):
            pages.append(cast("Page", value))
    if not pages:
        yield
        return
    log_path = _console_log_path(_nodeid_of(request))
    log_file: TextIO | None = None
    lines: list[str] = []
    # Once teardown starts the browser context is winding down and may still emit
    # console/pageerror events as it closes. Those late events must not write to
    # a closed file (ValueError -> "Error occurred in event listener" teardown
    # failure) and must not re-open the file (which would truncate the trace we
    # just captured). Flip this off first so late callbacks become no-ops.
    capturing = True

    def note(kind: str, text: str) -> None:
        # Relative milliseconds, not wall clock: what matters when reading this
        # back is the gap between two client decisions, and every absolute
        # timestamp has to be subtracted by hand before it can be read that way.
        nonlocal log_file, capturing
        if not capturing:
            return
        if log_file is None:
            # Lazily open so a test that emits nothing leaves no empty file. The
            # header keeps the trace identifiable even if the file is detached.
            # 0o700 dirs keep the listing private; the file is created at 0o600
            # via os.open so umask cannot briefly widen it to world-readable, and
            # there is no follow-up chmod whose failure could set log_file=None
            # and then crash the callback on None.write. A disk error must never
            # disturb the page's event loop, where `note` actually runs.
            try:
                log_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                # Harden the base dir too: a pre-existing one may carry looser
                # perms from an earlier layout, and the run dir's 0o700 alone
                # does not stop others from listing its name.
                _BROWSER_CONSOLE_DIR.chmod(0o700)
                log_path.parent.chmod(0o700)
            except OSError:
                pass
            try:
                fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                log_file = os.fdopen(fd, "w", encoding="utf-8", errors="replace")
                log_file.write(f"# run: {_run_id}\n")
                log_file.write(f"# test: {_nodeid_of(request)}\n")
                log_file.flush()
            except OSError:
                if log_file is not None:
                    try:
                        log_file.close()
                    except OSError:
                        pass
                log_file = None
        line = f"+{(time.monotonic() - started) * 1000:9.1f}ms  {kind}: {text}"
        lines.append(line)
        # Best-effort witness: a disk error must never disturb the page's event
        # loop, which is where `note` actually runs (Playwright console callback).
        if log_file is not None:
            try:
                log_file.write(line + "\n")
            except OSError:
                pass

    for wired in pages:
        wired.on("console", lambda message: note(message.type, message.text))
        wired.on("pageerror", lambda error: note("pageerror", str(error)))
        # Console "Failed to load resource" omits the URL; this names it.
        wired.on(
            "requestfailed",
            lambda failed: note(
                "requestfailed", f"{failed.method} {failed.url} {failed.failure}"
            ),
        )
    try:
        yield
    finally:
        # Stop accepting late events before the handle is released so a browser
        # context emitting final console/pageerror events on close cannot hit a
        # closed file (ValueError surfaced as a teardown error).
        capturing = False
        # Release the handle promptly; the file persists for post-run RCA even on
        # a green run, which is the whole point of the persistence.
        if log_file is not None:
            try:
                log_file.close()
            except OSError:
                pass
        log_file = None
        if lines:
            shown = lines[-_CONSOLE_TAIL_LINES:]
            dropped = len(lines) - len(shown)
            header = f"--- browser console ({len(lines)} lines"
            header += f", showing last {len(shown)}) ---" if dropped else ") ---"
            print("\n".join([header, *shown]))


def _nodeid_of(request: pytest.FixtureRequest) -> str:
    """This test's node id, as a string.

    `FixtureRequest.node` is untyped upstream, so every reading of it spreads
    `Unknown` into whatever it touches — the log path, the header line, and the
    two call sites' worth of diagnostics that follow. Narrowing once here keeps
    that to a single place with a definite answer.
    """
    return str(cast("Any", request).node.nodeid)


#: Production server kinds this process started, in order: the shard record's
#: witness that the runner's cut held at run time, not only at collection.
started_production_kinds: list[str] = []


def production_env(
    kind: str, extra: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Note `kind` as started here, and size its worker pool for its lane (H4)."""
    started_production_kinds.append(kind)
    return {VOICE_WORKERS_ENV: str(LANE_VOICE_WORKERS[kind]), **(extra or {})}


_ALIGNMENT_SILENCE_SECONDS = 3


@pytest.fixture(scope="session")
def real_voice_server(
    _real_voice_server_data_dir: Path,
    real_voice_server_log_path: Path,
) -> Iterator[str]:
    """Start a server with nothing standing in for hearing, thinking or speaking.

    Every other server here runs with ``THERAPY_TEST_MODE``, which replaces the
    voice detector, the recogniser, the model and the voice with stand-ins that
    drop all audio. That makes those lanes fast and deterministic, and it makes
    them structurally incapable of noticing that speech never becomes words —
    which is the failure the owner actually hits.

    One server for the whole lane, because there is only one of everything
    underneath it. Started per test, each one read three models into memory
    while the previous test's copy was still resident and the single model
    server answered both — and every budget in the lane, written for what the
    owner would sit through, was blown by machine contention no owner would
    ever create. The owner has one server running for days; sharing it here is
    also the more honest shape.
    """
    yield from track_push_server(
        "real_voice_server",
        _serve_isolated(
            _real_voice_server_data_dir,
            test_mode=False,
            wait_for_warm_models=True,
            log_path=real_voice_server_log_path,
            extra_env=production_env("real_voice_server"),
        ),
    )


# These browsers run on the host: without this they render to its real speaker
# (CoreAudio, macOS Now Playing), whose device stalls fail every AudioContext
# and freeze the page for seconds. Contexts and <audio> still run in real time
# against a fake sink. (test-harness.md trap 6b)
HERMETIC_AUDIO_OUTPUT = "--disable-audio-output"

# One network path, as a phone has: the host's other interfaces (OrbStack
# bridges, Wi-Fi, VPN) let the browser nominate a NAT'd pair the server cannot
# use and lose ~1 s to pair churn (test-harness.md trap 6f). Host candidates
# only; the TURN relay is still gathered and available.
ONE_NETWORK_PATH = "--force-webrtc-ip-handling-policy=default_public_interface_only"


def loop_aligned_capture(destination: Path) -> int:
    """Write the sentence plus alignment silence, and say how long the loop is.

    Chromium loops a fake-capture file end to end with no gap, so a recording
    that is only speech gives a held press no silence to start or finish in. The
    trailing silence is what makes one whole rendition observable, and the sample
    count it returns is what a test waits on to know it has heard one.

    Shared rather than inlined because two fixtures need the same file: the
    ordinary speaking page, and the persistent real-Chrome context the push tier
    runs in — which cannot be swapped for the former, since only a persistent
    profile keeps a push subscription alive.
    """
    assert SPOKEN_SENTENCE_WAV.exists(), (
        f"the spoken fixture is missing: {SPOKEN_SENTENCE_WAV}"
    )
    with wave.open(str(SPOKEN_SENTENCE_WAV), "rb") as source:
        params = source.getparams()
        assert (params.nchannels, params.sampwidth, params.framerate) == (
            1,
            2,
            16_000,
        ), f"the spoken fixture format changed: {params!r}"
        assert params.comptype == "NONE", (
            f"the spoken fixture is compressed: {params!r}"
        )
        frames = source.readframes(params.nframes)
    silence = bytes(
        _ALIGNMENT_SILENCE_SECONDS
        * params.framerate
        * params.nchannels
        * params.sampwidth
    )
    with wave.open(str(destination), "wb") as target:
        target.setparams(params)
        target.writeframes(frames + silence)
    return params.nframes + len(silence) // (params.nchannels * params.sampwidth)


def _profile_has_browser(profile: Path) -> bool:
    """Identify only an argv holding this test's unique profile, without signalling it."""
    process_list = subprocess.run(
        ["ps", "-axww", "-o", "command="],
        check=True, capture_output=True, text=True,
        # The browser cleanup envelope bounds this single process census.
        timeout=BROWSER_COMMAND_TIMEOUT_S,
    )
    flag = f"--user-data-dir={profile}"
    return any(line.endswith(flag) or f"{flag} " in line for line in process_list.stdout.splitlines())


@pytest.fixture
def voice_ctx(playwright: Playwright) -> Iterator[BrowserContext]:
    """Persistent REAL Chrome, speaking the same sentence every other lane speaks.

    Chromium lacks Google's API keys, so FCM registration fails there and AC-8a
    is unprovable; real Chrome has them. Persistence keeps the subscription
    across pages within the test. A new profile for each test keeps reused
    origins from inheriting subscriptions, caches or unfinished drafts.

    The microphone is the shipped fixture recording, not Chromium's beep. This
    context used to pass `--use-fake-device-for-media-capture`, which is not a
    Chrome flag — the real one is `--use-fake-device-for-media-stream` — so the
    flag was ignored, no fake device was installed, and the first test to hold
    the button here waited out its ceiling on "the microphone never reached a
    silence to start speaking from". A tier about push cannot get as far as a
    push without an utterance to answer, so the same loop-aligned capture the
    other speaking fixtures use is installed here too.
    """
    # Keep failed shutdown evidence outside pytest's automatically purged tmp_path.
    owned = Path(tempfile.mkdtemp(prefix="e2e-profile-")).resolve()
    profile = owned / "profile"
    try:
        profile.mkdir()
        capture_path = owned / "spoken-sentence-with-alignment-silence.wav"
        loop_samples = loop_aligned_capture(capture_path)
    except BaseException:
        shutil.rmtree(owned)
        raise
    try:
        ctx = playwright.chromium.launch_persistent_context(
            user_data_dir=profile,
            channel="chrome",
            # Leave Chrome startup to Playwright's own launch timeout, not its action timeout.
            args=[
                "--headless=new",  # container has no display
                "--no-sandbox",
                "--use-fake-ui-for-media-stream",
                "--use-fake-device-for-media-stream",
                f"--use-file-for-fake-audio-capture={capture_path}",
                "--autoplay-policy=no-user-gesture-required",
                HERMETIC_AUDIO_OUTPUT,
                ONE_NETWORK_PATH,
            ],
        )
        try:
            # Every page needs the loop length; adding the script needs one driver reply.
            with fail_after(BROWSER_COMMAND_TIMEOUT_S, "Chrome microphone setup"):
                ctx.add_init_script(f"window.__fakeMicLoopSamples = {loop_samples};")
            yield ctx
        finally:
            # Request disposal, tracing, and native close each get a command allowance.
            with fail_after(3 * BROWSER_COMMAND_TIMEOUT_S, "owned Chrome context shutdown"):
                ctx.close()
            if _profile_has_browser(profile):
                raise AssertionError("Chrome still holds the owned profile after close")
            shutil.rmtree(owned)
    except BaseException as error:
        if owned.exists():
            error.add_note(f"Chrome exit not confirmed; retained profile {profile}")
        raise


#: Ring buffers (cap 400) that witness WebRTC DataChannel delivery to the page.
#:
#: Why a separate recorder instead of reusing the existing ``window.__received``
#: the `_watch_the_wire` probe seeds in test_voice_real_pipeline.py: that probe
#: lives in a different file and only installs on pages that import it; the
#: real-voice lane opens its page here through `voice_page` and never calls it.
#: This one is installed on every real-voice page so a failing witness can say
#: whether the server-sent frames (the `voice.reply_words_sent` the app emits)
#: were DELIVERED to the page, or lost at channel close.
#:
#: Transparency is the whole point: a wrap that swallowed a message would
#: invalidate every voice test in the lane. The DOM dispatches each received
#: message to BOTH `channel.onmessage` and every `'message'` listener added by
#: `addEventListener`, so watching `addEventListener('message', …)` captures every
#: arrival without touching the app's own `onmessage` handler or its assignment.
#: No `onmessage` setter is wrapped — that path risks double-counting or losing
#: the app's handler, which is exactly the behaviour we must not break.
_DC_DELIVERY_PROBE = """
(() => {
  const DC_LOG_CAP = 400;
  const DC_MSG_LOG_CAP = 400;
  window.__dcLog = [];
  window.__dcMsgLog = [];
  const nativeCreate = RTCPeerConnection.prototype.createDataChannel;
  RTCPeerConnection.prototype.createDataChannel = function (...args) {
    const channel = nativeCreate.apply(this, args);
    const label = (args.length > 1 && args[1] && args[1].ordered === false && args[1].label) || args[0] || '';
    const pushLog = (ev) => {
      window.__dcLog.push({ t: performance.now(), ev, label });
      if (window.__dcLog.length > DC_LOG_CAP) window.__dcLog.shift();
    };
    channel.addEventListener('open', () => pushLog('open'));
    channel.addEventListener('close', () => pushLog('close'));
    channel.addEventListener('message', (event) => {
      const data = event.data;
      const byteLength = data instanceof ArrayBuffer
        ? data.byteLength
        : typeof data === 'string' ? data.length
        : data && data.byteLength !== undefined ? data.byteLength : 0;
      window.__dcMsgLog.push({ t: performance.now(), byteLength });
      if (window.__dcMsgLog.length > DC_MSG_LOG_CAP) window.__dcMsgLog.shift();
    });
    return channel;
  };
})();
"""


def _data_channel_delivery_log(page: Page) -> dict[str, list[dict[str, object]]]:
    """Read the page's DataChannel delivery witness for a failure report.

    Returns both ring buffers as plain dicts so a future witness can show
    whether server-sent frames reached the page. The buffers live on the page
    (`window.__dcLog`, `window.__dcMsgLog`); this only pulls them across the
    boundary. No waits, no assertions, no behaviour change.
    """
    return cast(
        "dict[str, list[dict[str, object]]]",
        page.evaluate(
            """() => ({
                dc_log: window.__dcLog || [],
                dc_msg_log: window.__dcMsgLog || [],
            })"""
        ),
    )


def _voice_page_factory(context: BrowserContext, origin: str) -> Callable[[], Page]:
    """Configure the test origin and open pages owned by the test context."""
    # The permission grant waits for one driver acknowledgement.
    with fail_after(BROWSER_COMMAND_TIMEOUT_S, "Chrome origin permissions"):
        context.grant_permissions(["microphone", "notifications"], origin=origin)
    # Registering the voice probe is a separate driver command.
    with fail_after(BROWSER_COMMAND_TIMEOUT_S, "Chrome voice probe installation"):
        context.add_init_script(_DC_DELIVERY_PROBE)

    def open_page() -> Page:
        # A new page waits for Chrome to expose its renderer, before navigation.
        with fail_after(BROWSER_COMMAND_TIMEOUT_S, "Chrome to open a voice page"):
            return context.new_page()

    return open_page


@pytest.fixture
def voice_page(voice_ctx: BrowserContext, real_voice_server: str) -> Iterator[Page]:
    """A real-Chrome page with push permissions for this server's origin."""
    with retire_owned_push_subscriptions(voice_ctx, real_voice_server, real_voice_server):
        yield _voice_page_factory(voice_ctx, real_voice_server)()


@pytest.fixture
def lifecycle_fault_page(
    voice_ctx: BrowserContext, lifecycle_fault_server: str
) -> Iterator[Page]:
    """`voice_page` for the lifecycle fault server: push granted for ITS origin."""
    with retire_owned_push_subscriptions(voice_ctx, lifecycle_fault_server, lifecycle_fault_server):
        yield _voice_page_factory(voice_ctx, lifecycle_fault_server)()


@pytest.fixture
def lifecycle_fault_pages(
    voice_ctx: BrowserContext, lifecycle_fault_server: str
) -> Iterator[Callable[[], Page]]:
    """Open as many `lifecycle_fault_page`s as a carrier needs, in one context.

    The lifecycle carriers drive two or three devices of one owner at once (C2
    §9 S7i: carriers 2, 2b, 3), so one page is not enough. One context, the
    persistent real-Chrome one, because the owner's push subscription lives
    there and every page shares it. The owned context closes all pages at teardown.
    """
    with retire_owned_push_subscriptions(voice_ctx, lifecycle_fault_server, lifecycle_fault_server):
        yield _voice_page_factory(voice_ctx, lifecycle_fault_server)


#: Exposed for future witnesses to pull the delivery buffers (see
#: `_data_channel_delivery_log`); mirrors `watch_the_wire = _watch_the_wire` in
#: test_voice_real_pipeline.py so the helper is reachable without a call site yet.
data_channel_delivery_log = _data_channel_delivery_log
