"""Shared test configuration and helpers for every suite.

Conveniences that live here so individual tests stay lean:

1. **Auto-marking by folder.** A test under ``tests/suites/<suite>/`` is tagged
   with the matching marker (``unit`` / ``integration`` / ``e2e``) automatically,
   so no file needs a ``pytestmark`` just to declare its suite. Selection then
   works everywhere: ``pytest -m unit``, ``pytest -m e2e``, etc. (the default
   ``addopts = -m "not e2e"`` keeps the browser suite opt-in).

2. **Repo root on ``sys.path``.** So ``from scripts.watchdog import ...`` resolves
   no matter how pytest was launched (plain ``pytest`` does not add the CWD the
   way ``python -m pytest`` does) — no per-file root-walk needed.

3. **Isolated storage + a ready TestClient.** The ``data_dir`` fixture redirects
   ``THERAPY_DATA_DIR`` at a throwaway temp dir — enforcing the "never touch the
   real /data" invariant centrally (internal specification, Hardening 7-9) — and ``client``
   hands back a FastAPI TestClient with the app's cached singletons reset around
   each test. Any test hitting the app must go through ``client`` so the reset
   is centralized (no module-level TestClient that leaks state or storage).

4. **Common building blocks** — ``repo_root``, ``free_port``, ``wait_until``, and
   ``ok_server`` — replace helpers that were copy-pasted across the reliability
   and watcher suites.

5. **Broad-log capture.** ``broad_log`` / ``capture_broad_log`` read the
   ``therapy.broad`` logger and, crucially, put it back. Five suites had grown
   their own copy of the same setup and every one of them left
   ``propagate = False`` behind, so any later test relying on records reaching
   the root logger saw nothing. ``broad_log_isolation`` fails the test that
   leaks rather than the one that later trips over it.
"""

from __future__ import annotations

import ipaddress
import os
import socket
import sys
import threading
import time
import warnings
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest

if TYPE_CHECKING:
    from fastapi.testclient import TestClient

# Folder name -> suite marker. A test's lane is decided by where it lives, so no test file has
# to remember to declare one.
#
# `dom` was missing here and every one of its 47 files hand-declared `pytestmark` instead. That
# worked only for as long as nobody forgot: an unmarked file under `tests/suites/dom/` still
# runs under `make test` (which filters only `-m "not e2e"`) while `make test-dom` silently
# skips it, so the lane gate would go green over a test it never ran. Adding it here is
# behaviour-identical today -- all 47 already carry the marker, and a duplicate marker is a
# no-op -- and it closes that hole for every file added from now on.
_SUITES = ("unit", "integration", "e2e", "dom", "meta")

# The app freezes its warmed heap out of cyclic GC before serving (`gc.freeze()`),
# and a freeze cannot be undone in the process that made it. An in-process app
# started by a test would freeze the test runner's own heap, so every later test
# that waits on a collection would depend on test order. Servers started in their
# own process (the e2e lane passes explicit `-e` flags) keep the shipped default.
os.environ.setdefault("THERAPY_GC_FREEZE", "0")
os.environ.setdefault("THERAPY_SMART_TURN_PREWARM", "0")


def _find_repo_root() -> Path:
    """Repo root = nearest ancestor holding pyproject.toml, else the fixed layout.

    The fallback exists because ``./pyproject.toml`` is a single-file Docker bind
    mount that goes stale whenever a host-side edit swaps its inode: the marker
    then vanishes inside the container and a bare ``next()`` would raise
    ``StopIteration`` and error every test at collection. ``make restart``
    re-resolves the mount; the proper fix is deferred to the test-hardening plan.
    """
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").exists():
            return parent
    fallback = Path(__file__).resolve().parents[1]  # <root>/tests/conftest.py
    warnings.warn(
        f"conftest: no pyproject.toml above {__file__}; using {fallback}. In the "
        "container the pyproject.toml bind mount is likely stale — run `make restart`.",
        stacklevel=2,
    )
    return fallback


# Make the repo importable (scripts/ is not a package) regardless of launcher.
REPO_ROOT = _find_repo_root()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Test utilities and suite imports depend on the repo being importable first.
from tests.scripts.verify_lanes import (  # noqa: E402
    partition_integration_files,
)
from tests.utils import current_chrome  # noqa: E402
from tests.utils.gate_void import session_exit  # noqa: E402

# Fixtures shared by every lane are registered here; lane-specific fixtures
# belong in that suite's conftest.
pytest_plugins = (
    "tests.fixtures.audio",
    "tests.fixtures.push_probe",
    "tests.fixtures.emulator",
    # Certifies declared voids per node; the run line below reports them.
    "tests.utils.gate_void_plugin",
    # Kills a node that never returns, so a lane fails instead of hanging.
    "tests.utils.hard_timeout_plugin",
    # Deterministic CI node-sharding filter and shard-verdict JSON writer (opt-in flags).
    "tests.utils.ci_shard_plugin",
)


def pytest_configure(config: pytest.Config) -> None:
    """Asked for the current-Chrome lane, a run starts on the pinned build or not at all."""
    if os.environ.get("THERAPY_TESTS_ALLOW_NETWORK") != "1":
        sys.addaudithook(_this_host_only)
    try:
        if current_chrome.requested():
            current_chrome.require()
    except current_chrome.CurrentChromeError as error:
        raise pytest.UsageError(str(error)) from error


def pytest_report_header(config: pytest.Config) -> str | None:
    if not current_chrome.requested():
        return None
    return f"browser lane: {current_chrome.LANE} (Chrome for Testing {current_chrome.pinned_version()})"


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Tag each test with its suite marker based on the folder it lives in."""
    for item in items:
        parts = item.path.parts
        for suite in _SUITES:
            if suite in parts:
                item.add_marker(getattr(pytest.mark, suite))
                break


# --- Run-validity verdict ---------------------------------------------------
#
# A run that loses tests still prints "N passed" and can still exit 0, so
# "did everything selected actually run?" was a comparison made by eye against
# a count hardcoded in prompts. That constant went stale on the first
# legitimate lane change. Below it is mechanical and lane-agnostic.

#: Suite markers a run can be made of. Superset of `_SUITES` (which drives
#: auto-marking by folder): `topology` declares its marker per file instead.
_VERDICT_SUITES = ("dom", "e2e", "integration", "meta", "topology", "unit")

#: Terminal-reporter stat categories meaning "this test reported an outcome".
#: Passing setup/teardown lands under "" and must not count. One test can land
#: in two of these (failed in call, error in teardown), so the tally is over
#: DISTINCT node ids: summing the lists yields `executed > selected` and would
#: manufacture a false alarm out of an ordinary teardown error.
_OUTCOME_CATEGORIES = ("passed", "failed", "error", "skipped", "xfailed", "xpassed")

#: Why the run stopped, captured from `pytest_keyboard_interrupt` -- the only
#: trace `pytest.exit(msg, returncode=0)` leaves. Measured on pytest 8.4.2: it
#: leaves `shouldstop`/`shouldfail` False and `exitstatus` a plain 0, i.e.
#: indistinguishable from a clean run by every other signal. That hookspec
#: takes no `config`, so this cannot live in `config.stash`; a module global is
#: safe here because pytest registers this file as ONE plugin object, and both
#: the writer and the reader below belong to it.
_interrupt_reason: str | None = None


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register `--lane`, the one input the verdict cannot derive for itself.

    Also `--e2e-shard-record`, declared here rather than in the e2e conftest so
    it exists for every invocation, however its paths are spelled.
    """
    parser.addoption(
        "--lane",
        action="store",
        default="ad-hoc",
        help=(
            "Lane name echoed in the run-validity verdict line. Declared, not "
            "inferred: pytest cannot tell the container half from someone "
            "running the same node ids on the host."
        ),
    )
    parser.addoption(
        "--e2e-shard-record",
        action="store",
        default=None,
        metavar="PATH",
        help=(
            "Write this e2e run's memory record (cgroup peak, per-server Pss) to "
            "PATH at session end. Set per shard by tests/scripts/run_e2e_shards.py."
        ),
    )


def pytest_keyboard_interrupt(excinfo: pytest.ExceptionInfo[BaseException]) -> None:
    """Record the stop reason; `Exit` and `Interrupted` both arrive here."""
    global _interrupt_reason
    detail = str(excinfo.value).strip()
    name = type(excinfo.value).__name__
    _interrupt_reason = f"{name}: {detail}" if detail else name


def _executed_node_ids(reporter: pytest.TerminalReporter) -> set[str]:
    """Node ids that reported an outcome, deduplicated."""
    node_ids: set[str] = set()
    for category in _OUTCOME_CATEGORIES:
        for report in reporter.stats.get(category, ()):
            if isinstance(report, pytest.TestReport):
                node_ids.add(report.nodeid)
    return node_ids


def _suites_of(session: pytest.Session, executed: set[str]) -> str:
    """Which suites the run was made of, derived from the run itself.

    Under xdist the controller does not collect (`DSession.pytest_collection`
    returns True), so `session.items` is empty there and the node ids it did
    receive are the only description available.
    """
    names: set[str] = set()
    if session.items:
        for item in session.items:
            names.update(
                mark.name
                for mark in item.iter_markers()
                if mark.name in _VERDICT_SUITES
            )
    else:
        for node_id in executed:
            names.update(part for part in node_id.split("/") if part in _VERDICT_SUITES)
    return ",".join(sorted(names)) or "none"


def _one_line(text: str) -> str:
    """Collapse a reason to one quote-free line so the verdict stays parseable."""
    return " ".join(text.split()).replace('"', "'")


def _stop_reason(session: pytest.Session, exitstatus: int) -> str | None:
    """Pytest's own account of why the run stopped early, if it has one.

    Anything that stops a run through pytest's machinery -- `-x`, a future time
    budget, a sampling mode -- lands in one of these, so it classifies as a
    truncation with no edit here. VOID stays narrowly "tests vanished and the
    runner cannot say why".
    """
    dsession = session.config.pluginmanager.get_plugin("dsession")
    flags: tuple[tuple[str, object], ...] = (
        ("shouldfail", session.shouldfail),
        ("shouldstop", session.shouldstop),
        # xdist's controller keeps its own, e.g. a worker taking a Ctrl-C.
        ("dsession.shouldstop", getattr(dsession, "shouldstop", False)),
    )
    for name, flag in flags:
        if isinstance(flag, str) and flag:
            return flag
        if flag:
            return name  # set as a bare bool: a declared stop carrying no text
    if _interrupt_reason is not None:
        return _interrupt_reason
    if exitstatus == pytest.ExitCode.INTERRUPTED:
        return "interrupted"
    return None


def _misplaced_container_tests(session: pytest.Session) -> list[str]:
    """Selected files that `make test` runs in the container, run here instead.

    The container/host split is a property of the Makefile, so any path-scoped run
    bypasses it silently: `pytest tests/suites/integration` outside the container
    drags in the pipecat half, which reds on a missing API key the container
    supplies. The failure names the key, not the reason, so the honest reading --
    "wrong runner" -- is the one it does not offer.

    Reported, never skipped: the run is still worth having, it just cannot be
    read as a verdict on those files.
    """
    if Path("/.dockerenv").exists():
        return []
    selected = {
        item.nodeid.split("::", 1)[0]
        for item in session.items
        if item.nodeid.startswith("tests/suites/integration/")
    }
    if not selected:
        return []
    try:
        container_half = set(partition_integration_files()["container"])
    except OSError:
        return []  # the partition is verify_lanes' problem to report, not ours
    return sorted(selected & container_half)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Emit one machine-readable verdict on whether the run is worth reading.

    The verdict itself never touches the exit. The void tally does, by the
    session table (`gate_void.session_exit`, spec ruling 2026-11-08 (3)): a
    VALID run whose only failures are certified voids exits 98; any red leaves
    pytest's exit as it is.
    """
    config = session.config
    if hasattr(config, "workerinput"):
        return  # xdist worker; only the controller holds aggregated stats
    if config.getoption("collectonly", False):
        return  # zero executed by design
    reporter: pytest.TerminalReporter | None = config.pluginmanager.get_plugin(
        "terminalreporter"
    )
    if reporter is None:
        return  # nothing counted the outcomes, so nothing can be concluded
    executed_ids = _executed_node_ids(reporter)
    # `items` is empty on an xdist controller, where `testscollected` carries
    # the count the workers reported. Both are POST-deselection: deselection is
    # legitimate here (`addopts = -m "not e2e and not topology"`), so a
    # pre-deselection count would mark every ordinary run VOID.
    selected = len(session.items) or session.testscollected
    executed = len(executed_ids)
    detail = ""
    if not selected:
        verdict = "VOID"
    elif executed >= selected:
        verdict = "VALID"
    elif (reason := _stop_reason(session, exitstatus)) is not None:
        verdict = "TRUNCATED"
        detail = f' reason="{_one_line(reason)}"'
    else:
        verdict = "VOID"
    lane = "-".join(str(config.getoption("lane")).split()) or "ad-hoc"
    # Imported here, not above: `pytest_plugins` loads it as a plugin after this
    # module runs, and an earlier import would cost it assertion rewriting.
    from tests.utils.gate_void_plugin import GateVoidPlugin

    voids = GateVoidPlugin.of(config)
    reds = voids.reds(reporter)
    # Terminates the progress line: `ensure_newline()` alone leaves the verdict
    # glued to `[100%]`, and the line is grepped anchored at column 0.
    reporter.write_line("")
    voids.write_lines(reporter)
    reporter.write_line(
        f"=== run: lane={lane} suites={_suites_of(session, executed_ids)} "
        f"selected={selected} executed={executed} verdict={verdict} "
        f"void={voids.voids} red={reds}{detail} ==="
    )
    session.exitstatus = session_exit(
        exitstatus,
        verdict=verdict,
        voids=voids.voids,
        reds=reds,
        failures=session.testsfailed,
    )
    if misplaced := _misplaced_container_tests(session):
        reporter.write_line(
            f"=== run: {len(misplaced)} file(s) belong to the container half and "
            f"ran on the host; reds in them are not evidence. Use `make test`. "
            f"First: {misplaced[0]} ==="
        )


# --- Isolated storage + TestClient ------------------------------------------


# Nothing calls this by name: pytest collects autouse fixtures and runs them
# itself, so the only caller is the runner.
@pytest.fixture(scope="session", autouse=True)
def _shared_embedding_weights() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    """Fetch the recall model once per worker, not once per test.

    Isolation is why every test gets a throwaway data directory, and the
    embedding cache lives inside one. That is right for the owner and wrong
    here: a real-pipeline test would download forty megabytes over the network
    in the middle of the turn it is measuring, and the next one would do it
    again. The weights are one immutable file at one pinned revision, carry
    nothing of anybody's, and are shared deliberately. An explicit setting
    still wins, so a run that wants true isolation can have it.

    Under pytest-xdist each worker gets its own session dir so concurrent
    cold-cache downloads don't collide.
    """
    worker = os.environ.get("PYTEST_XDIST_WORKER")
    if os.environ.get("THERAPY_EMBEDDINGS_CACHE_DIR"):
        yield
        return
    shared = Path.home() / ".cache" / "therapy" / "test-embeddings"
    if worker:
        shared = shared / worker
    os.environ["THERAPY_EMBEDDINGS_CACHE_DIR"] = str(shared)
    try:
        yield
    finally:
        os.environ.pop("THERAPY_EMBEDDINGS_CACHE_DIR", None)


@pytest.fixture(scope="session", autouse=True)
def _shared_shell_vendor_blobs() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    """Cache immutable /vendor/vad/ shell blobs once per worker, not once per test.

    Every TestClient startup persists the shell manifest archive into its throwaway
    data directory. Without a shared vendor cache, each test rewrites and fsyncs
    the same ~16 MB of immutable WASM and ONNX assets into tmp_path. Blobs are
    stored by SHA-256 digest and carry no user state; an explicit setting wins.
    """
    worker = os.environ.get("PYTEST_XDIST_WORKER")
    if os.environ.get("THERAPY_SHELL_VENDOR_CACHE_DIR"):
        yield
        return
    shared = Path.home() / ".cache" / "therapy" / "test-shell-vendor"
    if worker:
        shared = shared / worker
    os.environ["THERAPY_SHELL_VENDOR_CACHE_DIR"] = str(shared)
    try:
        yield
    finally:
        os.environ.pop("THERAPY_SHELL_VENDOR_CACHE_DIR", None)


# --- Tests stay on this host --------------------------------------------------

# A developer's or agent's shell can export provider settings. A model client
# that a test forgot to stub would read them and send the test's transcript to
# a real provider, on that account.
_PROVIDER_ENV_PREFIXES = ("ANTHROPIC_", "OPENAI_", "OPENROUTER_")
# Nothing listens on the discard port: an unstubbed default client is refused here.
_REFUSED_PROVIDER = "http://127.0.0.1:9"
_offhost_connections: list[str] = []


@pytest.fixture(scope="session", autouse=True)
def _no_provider_settings() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    with pytest.MonkeyPatch.context() as patch:
        for name in [n for n in os.environ if n.startswith(_PROVIDER_ENV_PREFIXES)]:
            patch.delenv(name)
        patch.setenv("ANTHROPIC_BASE_URL", _REFUSED_PROVIDER)
        yield


def _on_this_host(host: str) -> bool:
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return all(_on_this_host(str(info[4][0])) for info in socket.getaddrinfo(host, None))
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
        address = address.ipv4_mapped
    if address.is_loopback:
        return True
    # Only an address this machine owns can be bound; any other is off the host.
    family = socket.AF_INET6 if address.version == 6 else socket.AF_INET
    with socket.socket(family, socket.SOCK_DGRAM) as probe:
        try:
            probe.bind((str(address), 0))
        except OSError:
            return False
    return True


def _this_host_only(event: str, args: tuple[object, ...]) -> None:
    """Refuse, and record, any connection or datagram this process sends off the host."""
    if event not in ("socket.connect", "socket.sendto", "socket.sendmsg"):
        return
    sock, address = args[0], args[1]
    if getattr(sock, "family", None) not in (socket.AF_INET, socket.AF_INET6):
        return
    if not isinstance(address, tuple) or not address:
        return
    host = str(cast(tuple[object, ...], address)[0])
    if _on_this_host(host):
        return
    _offhost_connections.append(f"{event} {host}")
    raise PermissionError(f"tests stay on this host: refused {event} to {host}")


@pytest.fixture
def offhost_connections() -> list[str]:
    return _offhost_connections


@pytest.fixture(autouse=True)
def stays_on_this_host() -> Iterator[None]:
    """Fail the test that tried to leave, even when the code under test swallowed the refusal."""
    start = len(_offhost_connections)
    yield
    reached = _offhost_connections[start:]
    if reached:
        pytest.fail(f"this test tried to leave the host: {'; '.join(reached)}", pytrace=False)


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Point THERAPY_DATA_DIR at an isolated temp dir for the duration of a test.

    The pipeline keeps one store per data dir for the life of its process, each with
    a SQLite connection per pool thread; the dir dies with the test, so they do too.
    """
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    yield tmp_path
    pipeline = sys.modules.get("therapy.integrations.pipecat.pipeline")
    for cache in ("_memory_stores", "_user_models", "_lease_clocks"):
        cached = getattr(pipeline, cache, None)
        if isinstance(cached, dict):
            cast("dict[str, object]", cached).pop(str(tmp_path), None)


@pytest.fixture
def disk_backed_guard_fixture(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise guarded storage even when pytest's temp directory is tmpfs."""
    from therapy.server import data_marker

    def filesystem(_root: Path, _device: str) -> str:
        return "ext4"

    monkeypatch.setattr(data_marker, "_mount_type", filesystem)


def _reset_app_singletons() -> None:
    """Clear the app's lru_cache singletons so each test rebuilds them fresh."""
    from therapy.server import app as app_mod

    for cached in (
        "_store",
        "_model",
        "_research",
        "_insights",
        "proactivity_service",
        "_data",
        "_acceptance_agent",
        "_text_turn_service",
        "_turn_replies",
    ):
        singleton = getattr(app_mod, cached, None)
        if singleton is not None and hasattr(singleton, "cache_clear"):
            singleton.cache_clear()


@pytest.fixture
def clean_app_singletons() -> Iterator[None]:
    _reset_app_singletons()
    try:
        yield
    finally:
        _reset_app_singletons()


@pytest.fixture
def client(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """A FastAPI TestClient whose lru_cache singletons are reset for isolation.

    Depends on ``data_dir`` so the app reads/writes only the throwaway dir. The
    singletons are cleared before *and* after the test: before so a prior test's
    cached store (pinned to a prior temp dir) can't bleed in, after so the next
    test starts clean even if it does not take this fixture.

    Main warms no native model of its own any more; prewarm has dedicated tests.
    """
    from fastapi.testclient import TestClient

    from therapy.server import app as app_mod

    _reset_app_singletons()
    with TestClient(app_mod.app) as test_client:
        yield test_client
    _reset_app_singletons()


@pytest.fixture(autouse=True)
def gc_freeze_isolation() -> Iterator[None]:
    """Blame the test that freezes the runner's heap, not the tests after it.

    A frozen object is never examined by the cyclic collector again, so a test
    that leaks a freeze turns every later "this was collected" check into one
    that depends on test order.
    """
    import gc

    frozen_before = gc.get_freeze_count()
    yield
    assert gc.get_freeze_count() == frozen_before, (
        "this test froze the test runner's heap (gc.freeze); run the freeze in a "
        "subprocess or leave THERAPY_GC_FREEZE=0 for in-process apps"
    )


@pytest.fixture(autouse=True)
def gc_collection_isolation() -> Iterator[None]:
    """Blame the test that leaves the runner's collector changed, then undo it.

    Restored before the assert, so the tests after it run with the collector
    they expect and do not inherit the leak as their own starting state.
    """
    import gc

    enabled_before = gc.isenabled()
    threshold_before = gc.get_threshold()
    yield
    enabled_after = gc.isenabled()
    threshold_after = gc.get_threshold()
    gc.set_threshold(*threshold_before)
    if enabled_before:
        gc.enable()
    assert (enabled_after, threshold_after) == (enabled_before, threshold_before), (
        "this test left the test runner's cyclic collector changed "
        f"(enabled {enabled_before} -> {enabled_after}, thresholds "
        f"{threshold_before} -> {threshold_after}); an in-process start-up must "
        "resume full collections however its warm-up ends"
    )


@pytest.fixture(autouse=True)
def write_fence_isolation() -> Iterator[None]:
    """Give every test a process that may write, whatever the last one's worker did.

    `write_fence.WRITES` is process-wide and terminal (C2 §3): a worker hosted in this
    process that loses main revokes it, as it must, and every later write here would
    be refused. That is the behaviour under test, not a leak to blame, so it is reset.
    """
    from therapy import write_fence

    yield
    write_fence.WRITES = write_fence.WriteFence()


@pytest.fixture(autouse=True)
def attention_isolation() -> Iterator[None]:
    """Start and end every test with an idle process-wide attention state.

    Ending a voice pipeline sets `_the_last_conversation_ended_at` for 30s so
    production housekeeping gives the next connection room. Across unrelated
    tests in a shard that hold leaks into later housekeeping tests as a 30s
    stall. Defined before `foreground_isolation` so teardown runs after any
    arbiter has been detached.
    """
    from therapy.voice import attention

    attention.the_owner_was_answered()
    attention.the_owner_is_connected()
    attention.forget_the_last_conversation_ending()
    yield
    attention.the_owner_was_answered()
    attention.the_owner_is_connected()
    attention.forget_the_last_conversation_ending()


@pytest.fixture(autouse=True)
def foreground_isolation() -> Iterator[None]:
    """Blame the test that leaves an arbiter installed, not its next victim.

    `foreground.install` is process-wide (C2 LD22): one left behind makes every later
    `attention` and `floor` question an arbiter's, quite possibly a closed one's, so
    housekeeping in an unrelated test waits on a grant that never comes. Reset, then
    fail the culprit.
    """
    from therapy.voice import foreground

    yield
    leaked = foreground.current()
    foreground.install(None)
    assert leaked is None, (
        f"this test left {leaked!r} as the process's arbiter; pair "
        "`foreground.install(arbiter)` with `foreground.install(None)` however it ends"
    )


@pytest.fixture(autouse=True)
def scribe_isolation() -> Iterator[None]:
    """Blame the test that leaves a cached Scribe client behind, not its next victim.

    `scribe.configured()` caches `_configured` and `_resolved` process-wide. A test
    that monkeypatches `_resolved` without `_configured` leaks its `ScribeSTT` into
    every later voice test after teardown restores `_resolved` to True.
    """
    before_mod = sys.modules.get("therapy.speech.scribe")
    configured_before = getattr(before_mod, "_configured", None)
    yield
    if "therapy.speech.scribe" not in sys.modules:
        return
    from therapy.speech import scribe

    with scribe._routed_stt_lock:  # pyright: ignore[reportPrivateUsage]
        scribe._routed_stt.clear()  # pyright: ignore[reportPrivateUsage]
    leaked = scribe._configured  # pyright: ignore[reportPrivateUsage]
    stt_mode = os.environ.get("THERAPY_STT", "").strip().lower()
    if leaked is not configured_before and stt_mode in ("", "local"):
        scribe._configured = configured_before  # pyright: ignore[reportPrivateUsage]
        scribe._resolved = False  # pyright: ignore[reportPrivateUsage]
        pytest.fail(
            f"this test left therapy.speech.scribe._configured={leaked!r} behind; "
            "pair monkeypatch.setattr(scribe, '_resolved', False) with "
            "monkeypatch.setattr(scribe, '_configured', None)",
            pytrace=False,
        )


@pytest.fixture(autouse=True)
def embedding_worker_isolation() -> Iterator[None]:
    """Ensure no spawned `therapy-embeddings` child survives into a later test."""
    yield
    if "therapy.knowledge.embeddings" not in sys.modules:
        return
    from therapy.knowledge import embeddings

    with embeddings._worker_lock:  # pyright: ignore[reportPrivateUsage]
        workers = list(embeddings._workers.values())  # pyright: ignore[reportPrivateUsage]
        embeddings._workers.clear()  # pyright: ignore[reportPrivateUsage]
    for worker in workers:
        worker.close()


# --- Common building blocks -------------------------------------------------


@pytest.fixture
def repo_root() -> Path:
    """The repository root (the dir holding pyproject.toml)."""
    return REPO_ROOT


def _free_port() -> int:
    """Return an unused loopback TCP port.

    The port is freed before returning, so a TOCTOU race exists in theory (another
    thread or xdist worker could grab it). In practice the ephemeral-port range
    (32768-60999 on Linux) makes collision improbable even under many workers.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture
def free_port() -> Callable[[], int]:
    """Return a callable that hands out an unused loopback TCP port."""
    return _free_port


def _wait_until(predicate: Callable[[], bool], timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("condition was not met before timeout")


@pytest.fixture
def wait_until() -> Callable[..., None]:
    """Return a poller that blocks until ``predicate()`` is true or it times out."""
    return _wait_until


class _OkHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return  # silence the default request logging


@pytest.fixture
def ok_server() -> Iterator[str]:
    """A local HTTP server answering 200 to any GET; yields its base URL."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _OkHandler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        yield f"http://127.0.0.1:{int(server.server_address[1])}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=1.0)
