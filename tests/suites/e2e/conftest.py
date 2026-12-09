"""Fixtures for the PWA browser E2E (Playwright — run with `pytest -m e2e`).

Everything runs against an *isolated* server: a second uvicorn on a test port
with its own temp data dir. The E2E therefore never touches the real /data —
a scripted client sharing the container's store polluted the owner's sessions
during field testing (internal specification, Hardening 7-9), and this keeps the browser
tests deterministic besides.

This lane is split across the container boundary, and the split is deliberate.
**Pytest and the browser run on the host; the server runs in the container.**
A browser launched inside the container has its renderer killed on roughly 6%
of launches — measured at 8 crashes in 101 runs against 0 in 101 on the host,
with the cause narrowed to the VM itself and every in-container remedy refuted.
At that rate no full run of this lane ever passes. The server stays in the
container because that is where the models and the real runtime live, so the
thing under test is unchanged; only the browser moved to where it survives.

Two consequences show up throughout this file. Servers bind `0.0.0.0` on a port
from a range `compose.yaml` publishes, because an ephemeral loopback port
inside the container is unreachable from a host browser. And their data
directories live under `.e2e-tmp/`, bind-mounted at `/e2e-tmp`, because the
tests read back what the server wrote. See `.local/voice-messaging/test-harness.md`.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Generator, Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast

import pytest

from tests.fixtures.resource_arm import resource_arm
from tests.suites.e2e.browser_fixtures import (
    HERMETIC_AUDIO_OUTPUT,
    ONE_NETWORK_PATH,
    browser,
    browser_console,
    data_channel_delivery_log,
    lifecycle_fault_page,
    lifecycle_fault_pages,
    loop_aligned_capture,
    playwright,
    production_env,
    pytest_configure,
    pytest_configure_node,
    pytest_fixture_setup,
    pytest_runtest_call,
    pytest_runtest_setup,
    pytest_runtest_teardown,
    real_voice_server,
    started_production_kinds,
    track_push_server,
    voice_ctx,
    voice_page,
)
from tests.suites.e2e.queued_voice_server import (
    QUEUED_VOICE_FAULT_ENV,
    serve_queued_voice_fault,
)
from tests.suites.e2e.spoken import SPOKEN_SENTENCE, SPOKEN_SENTENCE_WAV
from tests.utils import current_chrome
from tests.utils.isolated_server import (
    _SCRATCH_ROOT,
    _serve_isolated,
    artifact_reports,
    memory_witnesses,
    note_test_report,
    read_container_memory,
)
from tests.utils.production_lanes import (
    KIND_REPORT_ENV,
    kind_report_lines,
)
from tests.utils.type_contracts import MarkerRequest
from therapy.server.lifecycle_fault import LIFECYCLE_FAULT_ENV
from therapy.server.stall_fault import STALL_FAULT_ENV
from therapy.voice.workers.stall_fault import WORKER_STALL_FAULT_ENV

if TYPE_CHECKING:
    from playwright.sync_api import Page, Playwright


# Pytest registers these imports at this directory boundary, not as a second plugin.
__all__ = [
    "browser",
    "browser_console",
    "data_channel_delivery_log",
    "lifecycle_fault_page",
    "lifecycle_fault_pages",
    "playwright",
    "resource_arm",
    "pytest_configure",
    "pytest_configure_node",
    "pytest_fixture_setup",
    "pytest_runtest_call",
    "pytest_runtest_setup",
    "pytest_runtest_teardown",
    "real_voice_server",
    "voice_ctx",
    "voice_page",
]

_TELEMETRY_BROWSERS = ("chromium", "firefox")

#: tests/suites/e2e/conftest.py -> tests/suites/e2e -> tests/suites -> tests -> repo.
REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "tests" / "data"
#: There is deliberately no BASE_URL here any more. It defaulted to
#: `http://localhost:3000` -- Grafana -- and `E2E_BASE_URL` was set nowhere, so
#: the one thing it actually reached, `grant_permissions(origin=...)`, granted
#: microphone and notifications to an origin no test ever loads. Every test
#: navigates to its own isolated server by absolute URL (`f"{server}/"`, ports
#: 8100-8120), so the context-level default was inert and only the permission
#: grant was live. Setting the variable would not have fixed it either: the
#: origin needing the grant changes per test with the port, so the grant belongs
#: beside the server that chose the port. See `voice_page`.


def pytest_report_collectionfinish(items: Sequence[pytest.Item]) -> list[str]:
    """Name each node's production server kinds, when the shard runner asks (H1).

    The runner cuts a shard wherever the kind changes, so no pytest process holds
    two production stacks; reading the fixture closure here is what lets it see
    `voice_page` -> `real_voice_server` as well as a direct request.
    """
    if os.environ.get(KIND_REPORT_ENV) != "1":
        return []
    return kind_report_lines(
        (item.nodeid, cast("list[str]", getattr(item, "fixturenames", [])))
        for item in items
    )


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[None]
) -> Generator[None, pytest.TestReport, pytest.TestReport]:
    """Credit each phase to the isolated servers the test used (keep on failure).

    `item.funcargs` holds every fixture value in the test's closure, so a
    server reached through `voice_page` is credited as much as a direct one;
    its teardown trims the bulk only once every test it served has passed.
    """
    report = yield
    funcargs = cast("dict[str, object]", getattr(item, "funcargs", {}))
    note_test_report(funcargs.values(), report)
    return report


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    """One `E2E artifacts:` line per isolated server: trimmed, or kept and why."""
    for line in artifact_reports():
        terminalreporter.write_line(line)


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session: pytest.Session) -> None:
    """Write this shard's memory record for the runner, once every server is gone.

    Last, so the session's servers are torn down and their witnesses taken; the
    cgroup's `memory.peak` then covers this whole epoch, which began at the
    runner's restart (spec C2 §8 H8). Only a run that names a record path writes.
    """
    raw_path = cast("str | None", session.config.getoption("e2e_shard_record", None))
    if not raw_path:
        return
    record = {
        "schema_version": 1,
        "cgroup": read_container_memory(),
        "servers": memory_witnesses(),
        "production_kinds_started": list(started_production_kinds),
    }
    path = Path(raw_path)
    temporary = path.with_suffix(".json.tmp")
    try:
        temporary.write_text(
            json.dumps(record, sort_keys=True) + "\n", encoding="utf-8"
        )
        temporary.replace(path)
    except OSError:
        pass  # the runner counts a shard without a record as unmeasured


def _scratch_dir(name: str) -> Path:
    """Make a uniquely named directory both sides of the mount can reach."""
    _SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f"{name}-", dir=_SCRATCH_ROOT))


@pytest.fixture(scope="session")
def e2e_server() -> Iterator[str]:
    """Start an isolated uvicorn with a throwaway data dir; yield its base URL.

    Waits for the voice gateway. The tests on this server press the button and
    expect the app to say it is listening inside eight seconds, and a server
    still building its voice runtime cannot answer an offer at all — the app
    shows "Starting up…", correctly, for the five to eleven seconds that build
    takes, and the budget expires against a server that was never asked the
    question. The wait is paid once for the session, and cold-start behaviour
    keeps its own fixture.
    """
    yield from _serve_isolated(_scratch_dir("e2e-data"), wait_for_voice_gateway=True)


@pytest.fixture
def fresh_e2e_server() -> Iterator[str]:
    """Start a server no earlier test has spoken to, for a test of an empty store.

    `e2e_server` is shared, and a test that ends the moment its recording is on
    the wire leaves that recording accepted and still being worked on when the
    next test arrives. An accepted recording is something said, so arrival
    rightly offers to resume it; a test whose premise is that there is nothing
    to resume needs a store that holds nothing.
    """
    yield from _serve_isolated(_scratch_dir("e2e-fresh"), wait_for_voice_gateway=True)


@pytest.fixture
def full_user_journey_data_dir() -> Path:
    """Expose the fresh journey server's host-visible data directory."""
    return _scratch_dir("journey")


@pytest.fixture
def full_user_journey_server(
    full_user_journey_data_dir: Path,
) -> Iterator[str]:
    """Start a fresh server for the stateful companion journey.

    Waits for the voice gateway: this journey asserts on a clean browser
    console, and it is the one fixture here that starts a server and points a
    browser at it immediately, so it is the one that lands inside the warming
    window rather than arriving late by accident.
    """
    yield from _serve_isolated(full_user_journey_data_dir, wait_for_voice_gateway=True)


@pytest.fixture
def memory_workspace_data_dir() -> Path:
    """Expose the memory workspace server's host-visible data directory."""
    return _scratch_dir("memory-workspace")


@pytest.fixture
def memory_workspace_server(memory_workspace_data_dir: Path) -> Iterator[str]:
    """Start a fresh server for the memory workspace, voice gateway or not.

    The workspace never posts an offer, so waiting for the voice runtime would
    buy this lane nothing it needs. It would also cost it the thing it tests:
    the workspace's own assertion is about two list loads OVERLAPPING, and on a
    fully warm server each load returns in about forty milliseconds and the
    second gesture arrives after the first has finished -- at which point the
    test correctly reports itself inconclusive rather than passing on a race it
    never ran. That the overlap comes from a server still busy elsewhere is a
    fragility worth naming, and it is named in the follow-up register; it is not
    something to fix by making an unrelated lane wait.
    """
    yield from _serve_isolated(memory_workspace_data_dir)


@pytest.fixture
def cold_server_data_dir() -> Path:
    """Expose the just-started server's host-visible data directory."""
    return _scratch_dir("cold-start")


@pytest.fixture
def cold_server(cold_server_data_dir: Path) -> Iterator[str]:
    """A server reached the instant it answers, with its warm-up still running.

    Every other fixture here either waits for the models or happens to arrive
    late, so the lane measures a server that has already paid its startup costs.
    The owner never gets that server. They get this one: the browser is pointed
    at the app the moment the process is up, and the voice stack is still being
    imported in a worker thread while the first offer is posted.

    `_await_health` and nothing after it, deliberately. Waiting on `/ready`
    would defeat the point, and waiting on `checks["models"]` would not even
    delay it — in test mode that check reads "disabled" from the first response,
    which is how every cold sample in the record came from a lane that believed
    it was waiting.
    """
    yield from _serve_isolated(cold_server_data_dir)


@pytest.fixture
def production_cold_server_data_dir() -> Path:
    """A fresh data directory per test, named for the real-pipeline stack it is."""
    return _scratch_dir("real-voice-cold")


@pytest.fixture
def production_cold_server_log_path(production_cold_server_data_dir: Path) -> Path:
    """Expose the cold production server's log, startup records included."""
    return production_cold_server_data_dir / "server.log"


@pytest.fixture
def production_cold_server(
    production_cold_server_data_dir: Path,
    production_cold_server_log_path: Path,
) -> Iterator[str]:
    """`cold_server` with real models and real workers (AC-13, C2 S12).

    Production mode, the real loaders, one conversation worker, and admission at
    `/health` alone: neither warm wait, so the page connects while the inference
    service loads its models and no worker is warm yet (C2 §4 rule 5 at boot).
    Function-scoped, so every test meets a server that has paid nothing; H1 keeps
    it out of every shard holding another production stack.
    """
    yield from _serve_isolated(
        production_cold_server_data_dir,
        test_mode=False,
        log_path=production_cold_server_log_path,
        extra_env=production_env("production_cold_server"),
    )


# The fixture keeps the private name its three consumers request; the function
# behind it is named publicly, because a type checker has no way to see that a
# fixture is wired by name and reads a private one as dead code.
@pytest.fixture(scope="session", name="_real_voice_server_data_dir")
def real_voice_server_data_dir() -> Path:
    """Allocate the shared real-pipeline server's isolated data directory."""
    return _scratch_dir("real-voice")


@pytest.fixture(scope="session")
def real_voice_server_log_path(_real_voice_server_data_dir: Path) -> Path:
    """Expose the real-pipeline server log while that server is running."""
    return _real_voice_server_data_dir / "server.log"


@pytest.fixture(scope="session", name="_exact_audio_server_data_dir")
def exact_audio_server_data_dir() -> Path:
    """Allocate the process-isolated AC-1 server's data directory."""
    return _scratch_dir("exact-audio")


@pytest.fixture(scope="session")
def exact_audio_server_held_turn_dump_dir(
    _exact_audio_server_data_dir: Path,
) -> Path:
    """Own the AC-1 server's host-visible held-turn WAV evidence directory."""
    path = _exact_audio_server_data_dir / "held-turn-dumps"
    path.mkdir(parents=True, exist_ok=False)
    return path


@pytest.fixture(scope="session")
def spoken_sentence() -> str:
    """What the English fixture WAV says, for tests that must match it back."""
    return SPOKEN_SENTENCE


@pytest.fixture(scope="session")
def real_voice_server_journal_path(_real_voice_server_data_dir: Path) -> Path:
    """Expose the real-pipeline server's interaction journal.

    The journal is what the app actually sent the model, recorded by the app
    itself. A test that reads the reply text instead is reading the model's
    behaviour, which is not the app's and is not deterministic; the context is
    the app's own decision and is.
    """
    return _real_voice_server_data_dir / "interaction-journal.sqlite3"


@pytest.fixture(scope="session")
def supervised_fault_server_data_dir() -> Path:
    """Allocate the supervised fault-injection server's isolated data directory."""
    return _scratch_dir("supervised-fault")


@pytest.fixture(scope="session")
def supervised_fault_server_log_path(supervised_fault_server_data_dir: Path) -> Path:
    """Expose the log the supervisor and its server both write to."""
    return supervised_fault_server_data_dir / "server.log"


@pytest.fixture(scope="session")
def supervised_fault_server(
    supervised_fault_server_data_dir: Path,
    supervised_fault_server_log_path: Path,
    request: pytest.FixtureRequest,
) -> Iterator[str]:
    """The shipped topology, with AC-15's synthetic GIL hold switched on.

    `scripts/watchdog.py` supervises the real-pipeline server, as the image's
    PID 1 does, so an instrument that lives in the supervisor is tested where
    it ships. `THERAPY_E2E_STALL_FAULT` adds the test-only route that freezes
    the loop with the GIL held; no other server in the lane carries it.
    """
    yield from _serve_isolated(
        supervised_fault_server_data_dir,
        test_mode=False,
        wait_for_warm_models=True,
        log_path=supervised_fault_server_log_path,
        supervised=True,
        observe_guest_stalls="r2_guest_relay" in request.fixturenames,
        extra_env=production_env(
            "supervised_fault_server",
            {STALL_FAULT_ENV: "1", WORKER_STALL_FAULT_ENV: "1"},
        ),
    )


@pytest.fixture(scope="session")
def queued_voice_fault_server_data_dir() -> Path:
    """Allocate the queued-reply fault server's isolated data directory."""
    return _scratch_dir("queued-voice-fault")


@pytest.fixture(scope="session")
def queued_voice_fault_server_log_path(
    queued_voice_fault_server_data_dir: Path,
) -> Path:
    """Expose the log the supervisor and its server both write to."""
    return queued_voice_fault_server_data_dir / "server.log"


@pytest.fixture(scope="session")
def queued_voice_fault_server(
    queued_voice_fault_server_data_dir: Path,
    queued_voice_fault_server_log_path: Path,
) -> Iterator[str]:
    """`supervised_fault_server` with the inference service's reply batch bound at 90 s.

    For the carrier proving a reply only queued behind another conversation's
    slow batch spends none of its quiet budget (SW2 R1, D3). Its stimulus holds
    that batch ~55 s so the reply queues long enough to tell HEAD's clock from
    the paused one; under the shipped 45 s bound (D4) that hold is a hang and the
    service is replaced mid-stimulus. The bound is a real setting (D8); the 45 s
    verdict itself is proven on `supervised_fault_server`.
    """
    yield from serve_queued_voice_fault(
        queued_voice_fault_server_data_dir,
        queued_voice_fault_server_log_path,
        production_env=production_env(
            "queued_voice_fault_server", QUEUED_VOICE_FAULT_ENV
        ),
    )


#: The reply batch suspect time (S, D1) the due-time carrier's server runs with:
#: past its ~21 s held batch, short of the shipped 45 s hang bound (D4).
_DUE_TIME_SUSPECT_SYNTHESIS_S: Final = "40"


@pytest.fixture(scope="session")
def due_time_fault_server_data_dir() -> Path:
    """Allocate the due-time fault server's isolated data directory."""
    return _scratch_dir("due-time-fault")


@pytest.fixture(scope="session")
def due_time_fault_server_log_path(due_time_fault_server_data_dir: Path) -> Path:
    """Expose the log the supervisor and its server both write to."""
    return due_time_fault_server_data_dir / "server.log"


@pytest.fixture(scope="session")
def due_time_fault_server(
    due_time_fault_server_data_dir: Path,
    due_time_fault_server_log_path: Path,
) -> Iterator[str]:
    """`supervised_fault_server` with a reply batch suspect only after 40 s.

    For the carrier proving the speech slot's due-time order at a real batch
    boundary (SW2 R3, D2): another conversation's held batch must end while my
    waiting reply and my newer utterance both still wait for the slot. Under
    the shipped 20 s suspect time (D1) the slot is lent at 20 s, which is when
    that held batch's own quiet deadline cancels it, so my newer decode would
    run beside it instead of waiting. S is a real setting (D8); the hang bound
    stays the shipped 45 s, well past the ~21 s hold. Lending at S is proven on
    `queued_voice_fault_server` (SW2 R1's carrier) and in the integration lane.
    The lifecycle seams stage my reply until that hold has begun.
    """
    yield from _serve_isolated(
        due_time_fault_server_data_dir,
        test_mode=False,
        wait_for_warm_models=True,
        log_path=due_time_fault_server_log_path,
        supervised=True,
        extra_env=production_env(
            "due_time_fault_server",
            {
                STALL_FAULT_ENV: "1",
                LIFECYCLE_FAULT_ENV: "1",
                "THERAPY_INFERENCE_SUSPECT_SYNTHESIS_S": _DUE_TIME_SUSPECT_SYNTHESIS_S,
            },
        ),
    )


@pytest.fixture(scope="session")
def lifecycle_fault_server_data_dir() -> Path:
    """Allocate the lifecycle fault-injection server's isolated data directory."""
    return _scratch_dir("lifecycle-fault")


@pytest.fixture(scope="session")
def lifecycle_fault_server_log_path(lifecycle_fault_server_data_dir: Path) -> Path:
    """Expose the lifecycle fault server's log while it is running."""
    return lifecycle_fault_server_data_dir / "server.log"


@pytest.fixture(scope="session")
def lifecycle_fault_server(
    lifecycle_fault_server_data_dir: Path,
    lifecycle_fault_server_log_path: Path,
) -> Iterator[str]:
    """The production stack the C2 lifecycle carriers fail, hold and release in.

    Spec C2 §8 H5: production mode, unsupervised, two conversation workers, and
    `THERAPY_E2E_LIFECYCLE_FAULT` switching on main's test-only seam routes; no
    other server in the lane carries it. Only lifecycle carriers run here, and
    H1 keeps it in shards of its own, apart from AC-15's `supervised_fault_server`.
    """
    yield from track_push_server(
        "lifecycle_fault_server",
        _serve_isolated(
            lifecycle_fault_server_data_dir,
            test_mode=False,
            wait_for_warm_models=True,
            log_path=lifecycle_fault_server_log_path,
            extra_env=production_env("lifecycle_fault_server", {LIFECYCLE_FAULT_ENV: "1"}),
        ),
    )


@pytest.fixture(scope="session")
def native_capture_diagnostic_server_data_dir() -> Path:
    """Allocate the no-dump native diagnostic server's isolated data directory."""
    return _scratch_dir("native-capture-diagnostic")


@pytest.fixture(scope="session")
def native_capture_diagnostic_server_log_path(
    native_capture_diagnostic_server_data_dir: Path,
) -> Path:
    """Expose the dedicated diagnostic server log without captured PCM dumps."""
    return native_capture_diagnostic_server_data_dir / "server.log"


@pytest.fixture(scope="session")
def native_capture_diagnostic_server(
    native_capture_diagnostic_server_data_dir: Path,
    native_capture_diagnostic_server_log_path: Path,
) -> Iterator[str]:
    """Start one warm real-pipeline server with held-turn dumps disabled."""
    yield from _serve_isolated(
        native_capture_diagnostic_server_data_dir,
        test_mode=False,
        wait_for_voice_gateway=True,
        wait_for_warm_models=True,
        log_path=native_capture_diagnostic_server_log_path,
        disable_held_turn_dump=True,
        extra_env=production_env("native_capture_diagnostic_server"),
    )


@pytest.fixture(scope="session")
def exact_audio_server(
    _exact_audio_server_data_dir: Path,
    exact_audio_server_held_turn_dump_dir: Path,
) -> Iterator[str]:
    """Start the real-pipeline server with AC-1's diagnostic dump enabled."""
    yield from _serve_isolated(
        _exact_audio_server_data_dir,
        test_mode=False,
        wait_for_voice_gateway=True,
        wait_for_warm_models=True,
        held_turn_dump_dir=exact_audio_server_held_turn_dump_dir,
        extra_env=production_env("exact_audio_server"),
    )


# libwebrtc narrates its own TURN handshake — the allocate it sent, the 401 it
# got back, whether it retried — and it is the only party that does. The JS layer
# cannot: `icecandidateerror` is proven capable and stays silent on the failing
# peer, because a port that is discarded is not a port that failed.
#
# Off by default, because it costs ~3.7k stderr lines per launch and the lane's
# gates have no use for them. Opt in with THERAPY_E2E_WEBRTC_LOG=1, and note the
# lines only leave the browser when Playwright is told to relay its stderr:
#
#   DEBUG=pw:browser THERAPY_E2E_WEBRTC_LOG=1 make e2e ARGS="..." 2>webrtc.log
#
# `--v=1` is what gates them, not `--log-level`: they read as `INFO:` but arrive
# through libwebrtc's VLOG bridge. `--log-file=` is ignored by this build.
_WEBRTC_LOG_ARGS = (
    ["--enable-logging=stderr", "--v=1"]
    if os.environ.get("THERAPY_E2E_WEBRTC_LOG") == "1"
    else []
)


# The other half of the browser Chromium does not narrate by default. A renderer
# in this lane stops answering a 4ms timer for 10.24-10.26s while the server's
# own liveness beat keeps ticking, and the victim is whichever synchronous IPC
# the page happens to make first — `getUserMedia` in the dom lane, currently
# `URL.createObjectURL` here. A victim that moves when you move the call is not
# the cause, so the question is what the browser process is doing, and only
# Chromium can answer it.
#
# `--vmodule` names source files rather than subsystems, so the patterns are
# wide enough to catch the audio manager, the blob registry and the mojo service
# host without pulling in the ~3.7k lines a global `--v=1` costs. Same opt-in
# shape and same stderr caveat as the WebRTC switch above:
#
#   DEBUG=pw:browser THERAPY_E2E_AUDIO_LOG=1 make e2e ARGS="..."
_AUDIO_LOG_ARGS = (
    [
        "--enable-logging=stderr",
        "--log-level=0",
        "--vmodule=*audio*=2,*blob*=2,*media_stream*=1,*service_process*=2",
    ]
    if os.environ.get("THERAPY_E2E_AUDIO_LOG") == "1"
    else []
)


def _speaking_page(playwright: Playwright, capture_path: Path) -> Iterator[Page]:
    """Launch a browser whose native fake microphone reads ``capture_path``."""
    browser = playwright.chromium.launch(
        **cast(dict[str, Any], current_chrome.launch_options()),
        headless=True,
        args=[
            HERMETIC_AUDIO_OUTPUT,
            ONE_NETWORK_PATH,
            *_WEBRTC_LOG_ARGS,
            *_AUDIO_LOG_ARGS,
            "--use-fake-device-for-media-stream",
            "--use-fake-ui-for-media-stream",
            f"--use-file-for-fake-audio-capture={capture_path}",
            # The reply has to have somewhere to arrive; without this the audio
            # element stays paused and its inbound stats never move.
            "--autoplay-policy=no-user-gesture-required",
            "--disable-dev-shm-usage",
            # Chromium's out-of-process audio service answers the third
            # getUserMedia of a page in ~10s (doc: test-harness.md:1145). The
            # dom lane disabled it; the e2e lane shares the same fake-mic path
            # and the same stall, which reds AC-1's create->offer_post budget on
            # an artifact of Chromium, not the app's own connect work.
            "--disable-features=AudioServiceOutOfProcess",
        ],
    )
    current_chrome.confirm(browser)
    context = browser.new_context(permissions=["microphone", "notifications"])
    try:
        yield context.new_page()
    finally:
        context.close()
        browser.close()


@pytest.fixture
def speaking_page(playwright: Playwright) -> Iterator[Page]:
    """A browser whose microphone plays a real sentence instead of a tone.

    Chromium's default fake device emits a beep, which is audio without being
    speech: it carries through the transport and the recogniser correctly makes
    nothing of it. Only a real recording exercises the path end to end.
    """
    assert SPOKEN_SENTENCE_WAV.exists(), (
        f"the spoken fixture is missing: {SPOKEN_SENTENCE_WAV}"
    )
    yield from _speaking_page(playwright, SPOKEN_SENTENCE_WAV)


@pytest.fixture
def another_speaking_page(playwright: Playwright) -> Iterator[Page]:
    """A second browser speaking the same sentence: a second person, at once.

    Its own browser, so its microphone, its connection and its conversation are
    its own while `speaking_page` talks in another.
    """
    assert SPOKEN_SENTENCE_WAV.exists(), (
        f"the spoken fixture is missing: {SPOKEN_SENTENCE_WAV}"
    )
    yield from _speaking_page(playwright, SPOKEN_SENTENCE_WAV)


@pytest.fixture
def loop_aligned_speaking_page(
    playwright: Playwright,
    tmp_path: Path,
) -> Iterator[Page]:
    """Play the real sentence with enough loop silence to align one capture."""
    capture_path = tmp_path / "spoken-sentence-with-alignment-silence.wav"
    loop_samples = loop_aligned_capture(capture_path)
    for page in _speaking_page(playwright, capture_path):
        page.add_init_script(f"window.__fakeMicLoopSamples = {loop_samples};")
        yield page


@pytest.fixture
def full_user_journey_page(playwright: Playwright) -> Iterator[Page]:
    """Use full Chromium so the full user journey is renderer-isolated."""
    browser = playwright.chromium.launch(
        **cast(dict[str, Any], current_chrome.launch_options({"channel": "chromium"})),
        headless=True,
        args=[
            HERMETIC_AUDIO_OUTPUT,
            ONE_NETWORK_PATH,
            "--use-fake-device-for-media-stream",
            "--use-fake-ui-for-media-stream",
            "--autoplay-policy=no-user-gesture-required",
            # Chromium's default /dev/shm use is the classic in-container
            # renderer-crash cause; fall back to /tmp instead.
            "--disable-dev-shm-usage",
        ],
    )
    current_chrome.confirm(browser)
    context = browser.new_context(
        permissions=["microphone", "notifications"],
        service_workers="block",
    )
    try:
        yield context.new_page()
    finally:
        context.close()
        browser.close()


@pytest.fixture
def touch_page(playwright: Playwright) -> Iterator[Page]:
    """A phone-shaped, touch-emulating page — the only way to get `pointer: coarse`.

    Chromium exposes the pointer media feature through device emulation and
    nowhere else (`Emulation.setEmulatedMedia` cannot override it), and
    Playwright's Firefox does not support `is_mobile` at all. So the behaviour
    that only exists on a touch device gets its own Chromium context rather
    than an assertion that quietly runs in the default fine-pointer lane and proves nothing.
    """
    browser = playwright.chromium.launch(
        **cast(dict[str, Any], current_chrome.launch_options()),
        headless=True,
        args=["--disable-dev-shm-usage", HERMETIC_AUDIO_OUTPUT, ONE_NETWORK_PATH],
    )
    current_chrome.confirm(browser)
    context = browser.new_context(
        viewport={"width": 390, "height": 844},
        is_mobile=True,
        has_touch=True,
        service_workers="block",
    )
    try:
        yield context.new_page()
    finally:
        context.close()
        browser.close()


@pytest.fixture
def installability_page(playwright: Playwright) -> Iterator[Page]:
    """Use isolated Chromium for Chrome's native installability verdict."""
    browser = playwright.chromium.launch(
        **cast(dict[str, Any], current_chrome.launch_options()),
        headless=True,
        args=["--disable-dev-shm-usage", HERMETIC_AUDIO_OUTPUT, ONE_NETWORK_PATH],
    )
    current_chrome.confirm(browser)
    context = browser.new_context()
    try:
        yield context.new_page()
    finally:
        context.close()
        browser.close()


@pytest.fixture
def connection_robustness_page(playwright: Playwright) -> Iterator[Page]:
    """Isolate deliberate WebRTC monkeypatch/failure tests from later pages."""
    browser = playwright.chromium.launch(
        **cast(dict[str, Any], current_chrome.launch_options({"channel": "chromium"})),
        headless=True,
        args=["--disable-dev-shm-usage", HERMETIC_AUDIO_OUTPUT, ONE_NETWORK_PATH],
    )
    current_chrome.confirm(browser)
    context = browser.new_context(service_workers="block")
    try:
        yield context.new_page()
    finally:
        context.close()
        browser.close()


@pytest.fixture
def webrtc_page(playwright: Playwright) -> Iterator[Page]:
    """Use an isolated fake-mic Chromium peer for WebRTC browser coverage."""
    browser = playwright.chromium.launch(
        **cast(dict[str, Any], current_chrome.launch_options()),
        headless=True,
        args=[
            HERMETIC_AUDIO_OUTPUT,
            ONE_NETWORK_PATH,
            "--use-fake-device-for-media-stream",
            "--use-fake-ui-for-media-stream",
            "--autoplay-policy=no-user-gesture-required",
            # Chromium's default /dev/shm use is the classic in-container
            # renderer-crash cause; fall back to /tmp instead.
            "--disable-dev-shm-usage",
            # The out-of-process audio service can stall ~10 s and then fail
            # every AudioContext at once; same remedy as the AC-1 browser above.
            "--disable-features=AudioServiceOutOfProcess",
        ],
    )
    current_chrome.confirm(browser)
    context = browser.new_context(permissions=["microphone", "notifications"])
    try:
        yield context.new_page()
    finally:
        context.close()
        browser.close()


@pytest.fixture
def trace_correlation_page(playwright: Playwright) -> Iterator[Page]:
    """Use full Chromium with a fake mic for page-to-offer trace correlation."""
    browser = playwright.chromium.launch(
        **cast(dict[str, Any], current_chrome.launch_options({"channel": "chromium"})),
        headless=True,
        args=[
            HERMETIC_AUDIO_OUTPUT,
            ONE_NETWORK_PATH,
            "--use-fake-device-for-media-stream",
            "--use-fake-ui-for-media-stream",
        ],
    )
    current_chrome.confirm(browser)
    context = browser.new_context(permissions=["microphone"])
    try:
        yield context.new_page()
    finally:
        context.close()
        browser.close()


@pytest.fixture
def service_worker_page(playwright: Playwright) -> Iterator[Page]:
    """Use isolated Chromium for Playwright's service-worker inspection API."""
    browser = playwright.chromium.launch(
        **cast(dict[str, Any], current_chrome.launch_options({"channel": "chromium"})),
        headless=True,
        args=["--disable-dev-shm-usage", HERMETIC_AUDIO_OUTPUT, ONE_NETWORK_PATH],
    )
    current_chrome.confirm(browser)
    context = browser.new_context()
    try:
        yield context.new_page()
    finally:
        context.close()
        browser.close()


# inject audio in-page via MediaStreamAudioDestinationNode, override getUserMedia before app JS runs


@pytest.fixture(scope="session")
def browser_type_launch_args(
    browser_type_launch_args: object,
    browser_name: str,
) -> dict[str, object]:
    # Fake mic so getUserMedia resolves headlessly without a real device and
    # without a permission dialog. Each engine has its own way of being told
    # and neither understands the other's: Chromium reads command-line flags,
    # Firefox reads prefs. Firefox was being handed the Chromium flags, which
    # it ignores, so it had no fake device and no granted capture permission --
    # and getUserMedia there neither resolves nor rejects. It waits, which left
    # connect() awaiting a microphone that was never coming and #status pinned
    # at "connecting…" until the test's ceiling expired.
    assert isinstance(browser_type_launch_args, dict)
    raw_launch_args = cast(dict[object, object], browser_type_launch_args)
    assert all(isinstance(key, str) for key in raw_launch_args)
    launch_args = cast(dict[str, object], raw_launch_args)
    if browser_name == "firefox":
        existing_prefs = launch_args.get("firefox_user_prefs", {})
        assert isinstance(existing_prefs, dict)
        prefs = cast(dict[str, object], existing_prefs)
        return {
            **launch_args,
            "firefox_user_prefs": {
                **prefs,
                # The fake device, and the reason a prompt never appears.
                "media.navigator.streams.fake": True,
                "media.navigator.permission.disabled": True,
                # Matches the autoplay allowance the Chromium arm already has,
                # so a played reply is not silently blocked on this engine only.
                "media.autoplay.default": 0,
                "media.autoplay.blocking_policy": 0,
                # The lane's TURN relay is on 127.0.0.1, and the client will not
                # post an offer whose SDP carries no relay candidate -- rightly,
                # since the server advertises only a private host candidate and
                # the relay is the only path that can carry a word. Firefox
                # declines ICE over loopback by default and reported the relay
                # unreachable (error 701, both transports) while coturn was up,
                # healthy and answering Chromium at the same address. Chromium
                # has no such policy, so this lane never had to say it before.
                # Nothing about the product depends on this: a real owner's
                # relay is not on loopback.
                "media.peerconnection.ice.loopback": True,
            },
        }
    existing_args = launch_args.get("args", [])
    assert isinstance(existing_args, list)
    raw_existing_args = cast(list[object], existing_args)
    assert all(isinstance(arg, str) for arg in raw_existing_args)
    typed_existing_args = cast(list[str], raw_existing_args)
    result: dict[str, object] = {
        **launch_args,
        "args": [
            *typed_existing_args,
            HERMETIC_AUDIO_OUTPUT,
            ONE_NETWORK_PATH,
            *_WEBRTC_LOG_ARGS,
            "--use-fake-device-for-media-stream",
            "--use-fake-ui-for-media-stream",
            "--autoplay-policy=no-user-gesture-required",
            # Chromium's default /dev/shm use is the classic in-container
            # renderer-crash cause; fall back to /tmp instead.
            "--disable-dev-shm-usage",
        ],
    }
    return result


@pytest.fixture
def browser_context_args(
    browser_context_args: object,
    request: pytest.FixtureRequest,
    browser_name: str,
) -> dict[str, object]:
    assert isinstance(browser_context_args, dict)
    raw_context_args = cast(dict[object, object], browser_context_args)
    assert all(isinstance(key, str) for key in raw_context_args)
    context_args = cast(dict[str, object], raw_context_args)
    result = {**context_args}
    if browser_name == "chromium":
        result["permissions"] = ["microphone", "notifications"]
    marker_request = cast(MarkerRequest, request)
    if marker_request.node.get_closest_marker("block_service_worker") is not None:
        result["service_workers"] = "block"
    # Phone-first: the built-in `page` renders the phone the client targets, so a
    # test meets the shipped mobile layout — the sessions slide-over, not the
    # ≥60rem desktop rail — unless it widens the viewport itself. Touch stays off,
    # so `(pointer: fine)` still holds for the focus-on-open lane.
    result.setdefault("viewport", {"width": 390, "height": 844})
    return result


@pytest.fixture(params=_TELEMETRY_BROWSERS, ids=_TELEMETRY_BROWSERS)
def telemetry_page(
    request: pytest.FixtureRequest,
    playwright: Playwright,
) -> Iterator[Page]:
    """Isolated Chromium/Firefox page for content-free telemetry tests."""
    browser_name = cast(str, request.param)
    browser_type = getattr(playwright, browser_name)
    # A missing browser is a lane that cannot run, not a lane with nothing to
    # say. Skipping here retired the cross-browser half of the telemetry
    # assertions silently: the run stayed green while Firefox was never opened,
    # so the one thing these tests exist to prove — that the client reports the
    # same way on an engine that is not Chromium — went unproven and unreported.
    assert Path(browser_type.executable_path).is_file(), (
        f"Playwright {browser_name} is not installed at "
        f"{browser_type.executable_path}. Install it (`playwright install "
        f"{browser_name}`) — this lane asserts cross-engine behaviour and "
        "cannot be satisfied by the browsers that happen to be present."
    )

    browser = browser_type.launch(
        headless=True,
        args=["--disable-dev-shm-usage", HERMETIC_AUDIO_OUTPUT, ONE_NETWORK_PATH]
        if browser_name == "chromium"
        else [],
        **(current_chrome.launch_options({"channel": "chromium"}) if browser_name == "chromium" else {}),
    )
    if browser_name == "chromium":
        current_chrome.confirm(browser)
    context = browser.new_context()
    try:
        yield context.new_page()
    finally:
        context.close()
        browser.close()
