"""Drive the real browser fixtures and pytest reporting without a browser."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import math
import shutil
import sys
import urllib.request
from collections.abc import Callable, Coroutine, Generator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from http.server import HTTPServer
from pathlib import Path
from textwrap import dedent
from types import ModuleType, SimpleNamespace
from typing import Never, cast
from urllib.request import Request

import greenlet
import pytest
from playwright.sync_api import BrowserContext, CDPSession, Page, Worker

from tests.suites.e2e import browser_fixtures, voice_helpers
from tests.suites.e2e import lifecycle_carriers as lifecycle
from tests.suites.e2e import (
    test_a_marked_push_outlives_the_worker_that_published_its_answer as part9,
)
from tests.suites.e2e import (
    test_an_answer_lands_as_a_real_os_notification_that_a_tap_opens as android,
)
from tests.suites.e2e import (
    test_an_answer_that_lands_while_the_app_is_hidden_reaches_the_owner_as_a_push as push,
)
from tests.suites.e2e import (
    test_backgrounding_while_holding_preserves_an_unsent_partial as held,
)
from tests.suites.e2e import (
    test_main_discovers_a_published_answer_its_worker_never_reported as discovery,
)
from tests.suites.e2e import (
    test_the_field_session_of_2026_07_28_still_works_end_to_end as field,
)
from tests.utils import deadline, gate_void, page_visibility, push_correlation
from tests.utils.server_events import JsonRecord, ServerEvent, ServerEventCursor

pytest_plugins = ("pytester",)

_ORIGIN = "http://127.0.0.1:8100"


class _ChromePage:
    def __init__(self, profile: Path) -> None:
        self.profile = profile
        self.closed = False

    def is_closed(self) -> bool:
        return self.closed

    def close(self) -> None:
        self.closed = True

    def goto(self, url: str, *, timeout: float = 30_000) -> None:
        assert url in (f"{_ORIGIN}/", f"{_ORIGIN}/#model")
        assert timeout == 30_000

    def evaluate(self, expression: str, _arg: object = None) -> object:
        # Fail at the boundary where Chrome would wait on the stale unsubscribe.
        raise AssertionError(f"prior-run browser operation must not run: {expression}")


class _ChromeContext:
    def __init__(self, profile: Path) -> None:
        self.profile = profile
        self.closed = False
        self.pages: list[_ChromePage] = []
        self.origins: list[str] = []
        self.scripts: list[str] = []
        self.observe_response: Callable[[object], None] | None = None
        self.route_request: Callable[[object], None] | None = None

    def route(self, _url: str, callback: Callable[[object], None]) -> None:
        self.route_request = callback

    def add_init_script(self, script: str) -> None:
        self.scripts.append(script)

    def on(self, event: str, callback: Callable[[object], None]) -> None:
        assert event == "response"
        self.observe_response = callback

    def remove_listener(self, event: str, callback: Callable[[object], None]) -> None:
        assert event == "response"
        assert self.observe_response is callback
        self.observe_response = None

    def grant_permissions(self, permissions: list[str], *, origin: str) -> None:
        assert permissions == ["microphone", "notifications"]
        self.origins.append(origin)

    def new_page(self) -> _ChromePage:
        page = _ChromePage(self.profile)
        self.pages.append(page)
        return page

    def close(self) -> None:
        assert self.profile.is_dir(), "profile removed before context closed"
        self.closed = True


class _PushRequest:
    method = "POST"

    def __init__(self, endpoint: str) -> None:
        self.post_data_json = {"endpoint": endpoint}


@pytest.mark.parametrize("shutdown", ["normal", "close-error", "still-live"])
def test_reused_origin_gets_a_fresh_profile_per_test(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, shutdown: str
) -> None:
    """Observe both launches, shared pages and deletion after each teardown."""
    launches: list[_ChromeContext] = []
    dirt_at_launch: list[list[str]] = []
    retired: list[str] = []
    commands: list[tuple[float, str]] = []
    endpoint = "https://push.invalid/owned-by-fake-profile"
    subscription_id = hashlib.sha256(endpoint.encode()).hexdigest()

    launch_options: list[dict[str, object]] = []

    class ChromeContext(_ChromeContext):
        def close(self) -> None:
            if shutdown == "close-error":
                raise RuntimeError("Chrome still running")
            super().close()

    def launch(*, user_data_dir: str | Path, channel: str, **options: object) -> _ChromeContext:
        assert channel == "chrome"
        profile = Path(user_data_dir)
        dirt_at_launch.append(sorted(path.name for path in profile.iterdir()))
        launch_options.append(options)
        context = ChromeContext(profile)
        launches.append(context)
        return context

    @pytest.fixture(scope="session")
    def playwright() -> SimpleNamespace:
        return SimpleNamespace(chromium=SimpleNamespace(launch_persistent_context=launch))

    @pytest.fixture
    def lifecycle_fault_server() -> str:
        return _ORIGIN

    @pytest.fixture
    def exercise_profile() -> Callable[[Callable[[], _ChromePage]], None]:
        def exercise(open_page: Callable[[], _ChromePage]) -> None:
            first, second = open_page(), open_page()
            assert first is not second
            assert first.profile == second.profile
            (first.profile / "stale-push-subscription").touch()
            observer = launches[-1].observe_response
            route = launches[-1].route_request
            if observer is not None:
                request = _PushRequest(endpoint)
                assert route is not None
                route(SimpleNamespace(request=request, continue_=lambda: None))
                observer(SimpleNamespace(
                    ok=True,
                    url=f"{_ORIGIN}/api/push/subscriptions",
                    request=request,
                ))

        return exercise

    def loop_aligned_capture(_destination: Path) -> int:
        return 16_000

    def retire(request: object, *, timeout: float) -> object:
        assert timeout == 30
        assert isinstance(request, Request)
        assert request.get_method() == "DELETE"
        retired.append(request.full_url)
        return nullcontext()

    def browser_present(_profile: Path) -> bool:
        return shutdown == "still-live"

    @contextmanager
    def capture_deadline(seconds: float, what: str) -> Generator[None]:
        commands.append((seconds, what))
        yield

    monkeypatch.setattr(browser_fixtures, "PROFILE", pytester.path / "shared", raising=False)
    monkeypatch.setattr(browser_fixtures, "loop_aligned_capture", loop_aligned_capture)
    monkeypatch.setattr(urllib.request, "urlopen", retire)
    monkeypatch.setattr(browser_fixtures, "_profile_has_browser", browser_present, raising=False)
    monkeypatch.setattr(browser_fixtures, "fail_after", capture_deadline)
    (pytester.path / "test_epoch.py").write_text(
        dedent("""
        import pytest

        @pytest.mark.parametrize("epoch", ["first", "second"])
        def test_epoch(epoch, lifecycle_fault_pages, exercise_profile):
            exercise_profile(lifecycle_fault_pages)
        """),
        encoding="utf-8",
    )
    plugin = ModuleType("fake_chrome_fixtures")
    vars(plugin).update(
        voice_ctx=browser_fixtures.voice_ctx,
        lifecycle_fault_pages=browser_fixtures.lifecycle_fault_pages,
        playwright=playwright,
        lifecycle_fault_server=lifecycle_fault_server,
        exercise_profile=exercise_profile,
    )
    result = pytester.runpytest_inprocess(
        "-p", "no:randomly", "-p", "no:playwright", plugins=[plugin]
    )
    assert len(launches) == 2, f"expected two Chrome launches, got {launches!r}"
    if shutdown != "normal":
        result.assert_outcomes(passed=2, errors=2)
        for context in launches:
            assert context.profile.is_dir(), f"unconfirmed shutdown deleted {context.profile}"
            result.stdout.fnmatch_lines([f"*{context.profile}*"])
            shutil.rmtree(context.profile.parent)
    else:
        result.assert_outcomes(passed=2)
        assert all("timeout" not in options for options in launch_options)
    assert retired == [f"{_ORIGIN}/api/push/subscriptions/{subscription_id}"] * 2
    assert commands.count((30, "Chrome origin permissions")) == 2
    assert commands.count((30, "Chrome voice probe installation")) == 2
    assert launches[0].profile != launches[1].profile
    assert dirt_at_launch == [[], []]
    for context in launches:
        assert len(context.pages) == 2
        assert context.origins == [_ORIGIN]
        assert "window.__fakeMicLoopSamples = 16000;" in context.scripts
        if shutdown == "normal":
            assert context.closed
            assert not context.profile.exists(), f"profile leaked: {context.profile}"


@pytest.mark.parametrize("case", ["accepted", "wrong-registration", "http-error"])
def test_part9_reaches_real_push_setup_without_a_prior_run_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Observe the production setup path until the fresh conversation opens."""
    (tmp_path / "stale-push-subscription").touch()
    log = tmp_path / "server.log"
    subscription_url = f"{_ORIGIN}/api/push/subscriptions"
    clicked: list[str] = []
    accepted: list[dict[str, object]] = []
    request = SimpleNamespace(
        method="POST", post_data_json={"endpoint": "https://push.invalid/current"}
    )
    response = SimpleNamespace(
        url=subscription_url, request=request, ok=case != "http-error", status=503,
    )
    clock = [0.0]

    class ConversationReached(Exception):
        """Stop before running any of the scenario."""

    class PushPage(_ChromePage):
        def wait_for_selector(self, selector: str, *, state: str, timeout: float) -> None:
            assert selector in ("#model-workspace", "#push-subscribe")
            assert state == "visible"
            assert timeout == 15_000

        def click(self, selector: str) -> None:
            clicked.append(selector)
            if selector == "#push-subscribe":
                clock[0] += 12

        def on(self, event: str, _callback: object) -> None:
            assert event == "response"

        def remove_listener(self, event: str, _callback: object) -> None:
            assert event == "response"

        def evaluate(self, expression: str, _arg: object = None) -> str:
            assert "pushManager.getSubscription()" in expression
            if case == "wrong-registration":
                return "https://push.invalid/previous"
            return "https://push.invalid/current"

        @contextmanager
        def expect_response(
            self, matches: Callable[[SimpleNamespace], bool], *, timeout: float
        ) -> Generator[SimpleNamespace]:
            assert timeout == 60_000
            assert not matches(SimpleNamespace(url="http://wrong.invalid", request=request))
            assert not matches(SimpleNamespace(url=subscription_url, request=SimpleNamespace(method="GET")))
            assert matches(response)
            yield SimpleNamespace(value=response)
            assert clicked[-1] == "#push-subscribe"
            clock[0] += 11  # Still leaves 49 seconds of post-click setup.

    class SubscriptionCursor:
        def __init__(self, path: Path) -> None:
            assert path == log

        def __enter__(self) -> SubscriptionCursor:
            return self

        def __exit__(self, *_error: object) -> None:
            pass

        def wait_for_fields(self, fields: dict[str, object], *, timeout: float) -> SimpleNamespace:
            assert timeout == 49.0
            accepted.append(fields)
            return SimpleNamespace(record=fields)

    def open_empty(_page: Page, _server: str) -> None:
        raise ConversationReached

    def noop(*_args: object, **_kwargs: object) -> None:
        pass

    monkeypatch.setattr(part9, "await_quiescence", noop)
    monkeypatch.setattr(push, "ServerEventCursor", SubscriptionCursor)
    monkeypatch.setattr(push_correlation, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(part9, "install_push_correlation", noop)
    monkeypatch.setattr(part9, "open_empty_conversation", open_empty)
    if case == "accepted":
        expected = pytest.raises(ConversationReached)
    elif case == "wrong-registration":
        expected = pytest.raises(AssertionError, match="registered endpoint")
    else:
        expected = pytest.raises(AssertionError, match="HTTP 503")
    with expected:
        part9.test_a_marked_push_outlives_the_worker_that_published_its_answer(
            lambda: cast("Page", PushPage(tmp_path)), _ORIGIN, log, (cast("HTTPServer", object()), [])
        )
    assert clicked == ['#memory-tabs [data-memory-tab="outreach"]', "#push-subscribe"]
    if case != "accepted":
        return
    assert accepted == [
        {
            "event.name": "api.request",
            "http.route": "/api/push/subscriptions",
            "operation": "POST",
            "outcome": "success",
        }
    ]


@pytest.mark.parametrize(
    ("phase", "cause"),
    [("setup", "expiry"), ("teardown", "expiry"), ("call", "expiry"),
     ("call", "other-cancel"), ("call", "race"), ("call", "fresh-cancel")],
)
def test_e2e_watchdog_reports_only_the_call(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, phase: str, cause: str
) -> None:
    """Deliver the timer in the dispatcher with a task parked in a sync call."""
    handler: object = None
    cancellations: list[tuple[object, ...]] = []

    def set_handler(_signal: int, replacement: object) -> object:
        nonlocal handler
        previous, handler = handler, replacement
        return previous

    def idle_timer(*_args: object) -> tuple[float, float]:
        return 0.0, 0.0

    def get_handler(_signum: int) -> object:
        return handler

    monkeypatch.setattr(
        deadline,
        "signal",
        SimpleNamespace(
            SIGALRM=deadline.signal.SIGALRM,
            ITIMER_REAL=deadline.signal.ITIMER_REAL,
            signal=set_handler,
            getsignal=get_handler,
            setitimer=idle_timer,
            getitimer=idle_timer,
        ),
    )

    @pytest.fixture
    def parked_browser_call() -> Callable[[], None]:
        def drive_call() -> None:
            loop = asyncio.new_event_loop()

            async def pending_browser_reply() -> None:
                parked = loop.create_future()
                task = asyncio.current_task()
                assert task is not None
                if cause in ("other-cancel", "race"):
                    loop.call_soon(task.cancel, "unrelated cancellation")
                if cause != "other-cancel":
                    assert callable(handler), "watchdog was not armed during the call"
                    loop.call_soon(handler, deadline.signal.SIGALRM, None)
                try:
                    await parked
                except asyncio.CancelledError as error:
                    cancellations.append(error.args)
                    raise

            def _sync() -> None:
                task = loop.create_task(pending_browser_reply())
                greenlet.greenlet(lambda: loop.run_until_complete(asyncio.wait({task}))).switch()
                task.result()

            try:
                try:
                    _sync()
                except asyncio.CancelledError:
                    if cause == "fresh-cancel":
                        raise asyncio.CancelledError() from None
                    raise
            finally:
                loop.close()

        return drive_call

    reports: list[pytest.TestReport] = []

    def pytest_runtest_logreport(report: pytest.TestReport) -> None:
        reports.append(report)

    plugin = ModuleType("browser_deadline_fixtures")
    vars(plugin).update(
        parked_browser_call=parked_browser_call,
        pytest_runtest_logreport=pytest_runtest_logreport,
    )
    for name in ("e2e_test_deadline", "pytest_fixture_setup", "pytest_runtest_call", "pytest_runtest_teardown"):
        if hasattr(browser_fixtures, name):
            setattr(plugin, name, getattr(browser_fixtures, name))
    (pytester.path / "test_browser_setup.py").write_text(
        dedent(f"""
        import pytest

        @pytest.fixture
        def speaking_page(parked_browser_call):
            if {phase!r} == "setup":
                parked_browser_call()
            yield
            if {phase!r} == "teardown":
                parked_browser_call()

        @pytest.mark.lifecycle_carrier
        def test_browser_setup(parked_browser_call, speaking_page):
            if {phase!r} == "call":
                parked_browser_call()
        """),
        encoding="utf-8",
    )
    pytester.makeini("[pytest]\nmarkers = lifecycle_carrier\n")
    pytester.runpytest_inprocess(
        "-p", "no:randomly", "-p", "no:playwright", plugins=[plugin]
    )
    outcomes = [(report.when, report.outcome) for report in reports]
    assert outcomes == {
        "setup": [("setup", "failed"), ("teardown", "passed")],
        "call": [("setup", "passed"), ("call", "failed"), ("teardown", "passed")],
        "teardown": [("setup", "passed"), ("call", "passed"), ("teardown", "failed")],
    }[phase]
    failure = next(report.longreprtext for report in reports if report.failed)
    call_s = browser_fixtures._TEST_DEADLINE_S  # pyright: ignore[reportPrivateUsage]
    assert len(cancellations) == 1
    if cause in ("expiry", "fresh-cancel"):
        assert f"test_browser_setup ({phase} phase)" in failure
        if phase == "call":
            assert f"waited {call_s:g}s" in failure
        assert "asyncio.exceptions.CancelledError" not in failure
    else:
        assert "CancelledError: unrelated cancellation" in failure
        assert cancellations == [("unrelated cancellation",)]
        assert f"waited {call_s:g}s" not in failure


@pytest.mark.parametrize("case", ["before-lookup", "at-expiry", "receipt-only"])
def test_exact_push_probe_wins_without_enumerating_chrome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str,
) -> None:
    """Use exact worker evidence first and once more when native enumeration expires."""
    path = "/#session/current"
    shown_event = {"name": "sw_notification_shown", "tag": "therapy-answer-available", "url": path, "received_at": 0.0}
    receipt = {"name": "sw_push", "outcome": "received", "payload_type": "answer_available",
               "expected_tag": "therapy-answer-available", "notification_url": path,
               "session_id": "current", "received_at": 0.0, "sw_event_at": 0}
    events = [] if case == "at-expiry" else [receipt]
    if case == "before-lookup":
        events.append(shown_event)
    now = [0.0]

    def observe_next_sample(interval: float) -> None:
        now[0] += interval
        if case == "receipt-only" and len(events) == 1:
            events.extend([shown_event, receipt.copy()])

    def clock() -> float:
        return now[0]

    monkeypatch.setattr(discovery, "time", SimpleNamespace(monotonic=clock, time=clock, sleep=observe_next_sample))
    monkeypatch.setattr(push, "time", SimpleNamespace(monotonic=clock))

    class Browser(_ChromePage):
        def evaluate(self, expression: str, _arg: object = None) -> object:
            assert case == "at-expiry", "exact evidence must not query the native UI"
            events.extend([shown_event, receipt])
            now[0] = 30.0
            raise deadline.DeadlineExpired(30, "Chrome to read the answer notification")

    shown, receipts = discovery.await_the_answer_push(
        cast("Page", Browser(tmp_path)), events, path,
        expires_at=discovery.time.time() + 30,
        query_native=case != "receipt-only",
        read_worker_receipts=lambda: _acknowledged_pushes(events),
    )
    assert shown is not None
    assert shown.get("url") == path
    assert len(receipts) == (2 if case == "receipt-only" else 1)


@pytest.mark.parametrize("cancelled", [False, True])
def test_field_diagnostics_cleanup_does_not_replace_primary_error(
    tmp_path: Path, cancelled: bool,
) -> None:
    """Close even when the scenario reserve has elapsed."""
    class Diagnostics(_ChromePage):
        def goto(self, url: str, *, timeout: float = 30_000) -> None:
            raise ValueError("primary navigation error")

        def close(self) -> None:
            super().close()
            if cancelled:
                raise asyncio.CancelledError("tab close error")
            raise RuntimeError("tab close error")

    class Budget:
        def seconds(self, limit: float, *, reserve: float) -> float:
            assert reserve != 480, "cleanup consulted the scenario budget"
            return limit

        def milliseconds(self, limit: int, *, reserve: float) -> int:
            return limit

    diagnostics = Diagnostics(tmp_path)
    page = cast("Page", SimpleNamespace(context=SimpleNamespace(new_page=lambda: diagnostics)))
    run = cast(
        "Callable[[Page, str, object], object]",
        field._gcm_registration_witness,  # pyright: ignore[reportPrivateUsage]
    )
    with pytest.raises(ValueError, match="primary navigation error") as failure:
        run(page, _ORIGIN, Budget())
    assert diagnostics.closed
    assert failure.value.__notes__ == ["GCM diagnostics cleanup failed: tab close error"]


@pytest.mark.parametrize("phase", ["install", "pcm-prepare", "renderer-clock"])
def test_distinct_operations_get_their_own_budget(
    monkeypatch: pytest.MonkeyPatch, phase: str,
) -> None:
    durations: list[float] = []
    guarded: list[str] = []

    @contextmanager
    def capture(seconds: float, what: str) -> Generator[None]:
        durations.append(seconds)
        guarded.append(what)
        try:
            yield
        finally:
            guarded.pop()

    class AtBoundary(Exception):
        """Stop at the budget under test."""

    def reach_boundary(*_args: object, **_kwargs: object) -> None:
        raise AtBoundary

    def no_setup(*_args: object) -> None:
        pass

    if phase == "install":
        monkeypatch.setattr(voice_helpers, "fail_after", capture)
        with pytest.raises(AtBoundary):
            voice_helpers.open_empty_conversation(
                cast("Page", SimpleNamespace(add_init_script=reach_boundary)), _ORIGIN
            )
        assert durations == [30]
    elif phase == "pcm-prepare":
        monkeypatch.setattr(held, "fail_after", capture)
        monkeypatch.setattr(held, "_start_new_conversation", no_setup)
        monkeypatch.setattr(held, "_press_and_hold", no_setup)
        monkeypatch.setattr(held, "_snapshot", no_setup)
        monkeypatch.setattr(held, "_wait_for_observable", reach_boundary)
        exercise = cast("Callable[[Page, str], object]", inspect.unwrap(held.backgrounded_hold))
        evaluated: list[str] = []

        def evaluate(expression: str, *args: object) -> dict[str, object] | None:
            if "OrderedDispatch.prototype.reserve" in expression:
                assert not args
                assert durations == [held.BROWSER_COMMAND_TIMEOUT_S]
                assert guarded == ["observe real upload reservations"], (
                    f"the reservation script ran under {guarded!r}"
                )
                evaluated.append("reserve")
                return None
            assert "window.__playHeldUtterance" in expression
            assert not guarded, f"PCM preparation ran inside the {guarded!r} guard"
            evaluated.append("pcm")
            return {"contextState": "running"}

        with pytest.raises(AtBoundary):
            exercise(cast("Page", SimpleNamespace(evaluate=evaluate)), _ORIGIN)
        assert evaluated == ["reserve", "pcm"], (
            "observation must follow one reservation script, then one PCM preparation"
        )
        assert durations == [held.BROWSER_COMMAND_TIMEOUT_S], (
            "PCM preparation belongs to the fixture setup guard"
        )
    else:
        monkeypatch.setattr(field, "fail_after", capture)

        def evaluate_bounded(expression: str, argument: object) -> int:
            assert "Promise.race" in expression
            assert argument == ["() => Date.now()", None, 2_000]
            return 10

        result = field._bounded_evaluate(  # pyright: ignore[reportPrivateUsage]
            cast("Page", SimpleNamespace(evaluate=evaluate_bounded)),
            "() => Date.now()", None, timeout_ms=2_000,
        )
        assert result == 10
        assert durations == [32]


def test_emulator_reset_observes_deletion_and_revocation() -> None:
    navigations: list[str] = []

    def evaluate(script: str) -> None:
        assert navigations == [f"{_ORIGIN}/manifest.webmanifest"]
        assert "await new Promise" in script
        assert "deletion.onsuccess" in script
        assert "deletion.onblocked" in script
        assert "deletion.onblocked = () => reject" not in script
        assert "if (await reg.pushManager.getSubscription())" in script

    android._forget_what_an_earlier_run_left(  # pyright: ignore[reportPrivateUsage]
        cast("Page", SimpleNamespace(goto=navigations.append, evaluate=evaluate)), _ORIGIN,
    )
    assert navigations[-1] == "about:blank"


def test_browser_fixture_scope_covers_startup_and_audio_setup() -> None:
    assert vars(browser_fixtures).get("playwright") is not None, (
        "the nested conftest must own and guard session Playwright startup"
    )
    fixture = SimpleNamespace(argname="backgrounded_hold")
    request = SimpleNamespace(node=SimpleNamespace(name="audio"))
    guard = browser_fixtures.pytest_fixture_setup(
        cast("pytest.FixtureDef[object]", fixture), cast("pytest.FixtureRequest", request)
    )
    next(guard)
    try:
        assert deadline.signal.getitimer(deadline.signal.ITIMER_REAL)[0] > 0, (
            "backgrounded_hold is not guarded"
        )
    finally:
        guard.close()


def test_unanswered_subscription_is_retired_before_origin_reuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    endpoint = "https://push.invalid/unanswered"
    origin = "http://127.0.0.1:8101"
    removed: list[str] = []
    blocked_late: list[bool] = []
    request = _PushRequest(endpoint)

    class Context:
        dispatch: Callable[[], None]

        def __init__(self) -> None:
            self.dispatch = self._dispatch_without_route

        def on(self, _event: str, _callback: object) -> None:
            pass

        def remove_listener(self, _event: str, _callback: object) -> None:
            pass

        def route(self, _url: str, callback: Callable[[object], None]) -> None:
            def forward() -> None:
                assert not removed
            self.dispatch = lambda: callback(
                SimpleNamespace(request=request, continue_=forward, abort=lambda: blocked_late.append(True))
            )

        def _dispatch_without_route(self) -> None:
            pass  # The old fixture observes nothing unless a response arrives.

    def delete(request: Request, *, timeout: float) -> object:
        removed.append(request.full_url)
        return nullcontext()

    monkeypatch.setattr(urllib.request, "urlopen", delete)
    context = Context()
    window = push_correlation.retire_owned_push_subscriptions
    with pytest.raises(RuntimeError, match="indeterminate"):
        with window(cast("BrowserContext", context), origin, origin):
            context.dispatch()
    assert removed == [f"{origin}/api/push/subscriptions/{hashlib.sha256(endpoint.encode()).hexdigest()}"]
    context.dispatch()
    assert blocked_late == [True]
    with pytest.raises(RuntimeError, match="reuse"):
        with window(cast("BrowserContext", context), origin, origin):
            pass


def test_restore_visibility_budgets_send_and_detach_separately(monkeypatch: pytest.MonkeyPatch) -> None:
    allowances: list[float] = []

    @contextmanager
    def budget(seconds: float, _what: str) -> Generator[None]:
        allowances.append(seconds)
        yield

    monkeypatch.setattr(page_visibility, "fail_after", budget)
    def noop(*_args: object) -> None:
        pass

    session = SimpleNamespace(send=noop, detach=noop)
    page_visibility.show_page(cast("Page", object()), cast("CDPSession", session))
    assert allowances == [30, 30]


def test_held_page_hide_budgets_each_command(monkeypatch: pytest.MonkeyPatch) -> None:
    allowances: list[float] = []

    @contextmanager
    def budget(seconds: float, _what: str) -> Generator[None]:
        allowances.append(seconds)
        yield

    def noop(*_args: object) -> None:
        pass

    def visible(*_args: object) -> bool:
        return False

    session = SimpleNamespace(send=noop, detach=noop)

    def attach(_page: Page) -> object:
        return session

    monkeypatch.setattr(held, "fail_after", budget)
    page = cast("Page", SimpleNamespace(
        context=SimpleNamespace(new_cdp_session=attach), evaluate=visible,
    ))
    held._hide_page(page)  # pyright: ignore[reportPrivateUsage]
    assert allowances == [30] * 6


def test_push_probe_installation_budgets_each_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    allowances: list[float] = []
    installed: list[object] = []

    @contextmanager
    def budget(seconds: float, _what: str) -> Generator[None]:
        allowances.append(seconds)
        yield

    def install(_script: str, arguments: object) -> None:
        installed.append(arguments)

    def listen(_event: str, _callback: object) -> None:
        pass

    workers = [SimpleNamespace(url="https://example.invalid/sw.js", evaluate=install) for _ in range(2)]
    page = cast("Page", SimpleNamespace(context=SimpleNamespace(service_workers=workers, on=listen)))
    monkeypatch.setattr(push_correlation, "fail_after", budget)
    push_correlation.install_push_correlation(page, probe_port=9099, answer_tag="answer")
    assert allowances == [30, 30]
    assert len(installed) == 2


@pytest.mark.parametrize("case", ["stable", "ledger-lost", "worker-replaced"])
def test_push_ledger_requires_continuous_worker_evidence(case: str) -> None:
    witness = {"reported": True}
    handlers: list[Callable[[Worker], None]] = []

    class ProbeWorker:
        url = "https://example.invalid/sw.js"

        def evaluate(self, script: str, _args: object = None) -> object:
            if script == "() => self.__fieldPushReceipts":
                return None if case == "ledger-lost" else [witness]
            return None

    def listen(event: str, handler: Callable[[Worker], None]) -> None:
        assert event == "serviceworker"
        handlers.append(handler)

    page = cast("Page", SimpleNamespace(context=SimpleNamespace(
        service_workers=[ProbeWorker()], on=listen,
    )))
    read = push_correlation.install_push_correlation(page, probe_port=9099, answer_tag="answer")
    if case == "stable":
        assert read() == [witness]
        return
    if case == "worker-replaced":
        handlers[0](cast("Worker", ProbeWorker()))  # Even a transient worker makes coverage uncertain.
    with pytest.raises(AssertionError, match="push receipt report unprovable"):
        read()


@pytest.mark.parametrize("stamp", [99.0, 131.0], ids=["before-release", "late"])
def test_out_of_window_push_sample_cannot_pass(
    monkeypatch: pytest.MonkeyPatch, stamp: float,
) -> None:
    path = "/#session/current"
    samples = iter([0.0, 32.0])
    monkeypatch.setattr(discovery, "time", SimpleNamespace(monotonic=lambda: next(samples), time=lambda: 100.0))
    events = [
        {"name": "sw_notification_shown", "tag": "therapy-answer-available", "url": path, "received_at": 120.0},
        _answer_push_receipt(stamp * 1_000, stamp),
    ]
    shown, receipts = discovery.await_the_answer_push(
        cast("Page", object()), events, path, expires_at=130.0, query_native=False, not_before=100.0,
        read_worker_receipts=lambda: _acknowledged_pushes(events),
    )
    assert shown is not None
    assert receipts == []


@pytest.mark.parametrize("case", ["duplicate", "duplicate-native", "delayed-poll"])
def test_exactly_once_uses_the_release_cutoff(monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    path = "/#session/current"
    duplicate = case != "delayed-poll"
    wall = [102.0 if duplicate else 104.0]
    stamp = 102.0 if duplicate else 131.0
    receipt = _answer_push_receipt(stamp * 1_000, stamp)
    events = [
        {"name": "sw_notification_shown", "tag": "therapy-answer-available", "url": path, "received_at": 102.0},
        receipt,
    ]

    def advance(interval: float) -> None:
        wall[0] += interval
        if duplicate and len(events) == 2 and wall[0] >= 103:
            events.append(_answer_push_receipt(wall[0] * 1_000, wall[0]))

    monkeypatch.setattr(discovery, "time", SimpleNamespace(
        monotonic=lambda: wall[0] - 100, time=lambda: wall[0], sleep=advance,
    ))
    _, receipts = discovery.await_the_answer_push(
        cast("Page", object()), events, path, expires_at=130.0, not_before=100.0,
        query_native=case == "duplicate-native",
        read_worker_receipts=lambda: _acknowledged_pushes(events),
    )
    assert len(receipts) == (2 if duplicate else 0)
    assert wall[0] == 130.0


_ANSWER_URL = "/#session/current"


def _acknowledged_pushes(events: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    return [{**event, "reported": True} for event in events if event.get("name") == "sw_push"]


def _answer_push_receipt(worker_ms: float, collector_epoch: float) -> dict[str, object]:
    return {
        "name": "sw_push",
        "outcome": "received",
        "payload_type": "answer_available",
        "expected_tag": "therapy-answer-available",
        "notification_url": _ANSWER_URL,
        "session_id": "current",
        "sw_event_at": worker_ms,
        "received_at": collector_epoch,
    }


@pytest.mark.parametrize(
    ("generated", "observed", "first", "second", "expected", "cutoff"),
    [
        (100.0, 102.0, 102.0, 103.0, 2, 130.0),
        (100.25, 100.0, 100.5, 130.125, 2, 130.25),
        (99.8, 102.0, 102.0, 129.9, 2, 130.005),
        (100.2, 102.0, 130.1, None, 0, 130.005),
    ],
    ids=["first-shown", "clock-skew", "offset-hides-duplicate", "offset-admits-late"],
)
def test_t1_counts_a_second_receipt_before_its_cutoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, generated: float, observed: float, first: float,
    second: float | None, expected: int, cutoff: float,
) -> None:
    server_stamp = {
        99.8: "1970-01-01T00:01:42.800Z",
        100.2: "1970-01-01T00:01:43.200Z",
    }.get(generated)
    start = (
        _fake_clock_sample(monkeypatch, tmp_path / "server.log", server_stamp, host_before=103.0)(generated)
        if server_stamp is not None else lifecycle.HostTimeBounds(generated, generated)
    )
    wall = [observed]
    events: list[dict[str, object]] = []
    send = SimpleNamespace(ordinal=2, record={"event.name": "voice.answer_push"})
    cursor = cast("ServerEventCursor", SimpleNamespace(snapshot=lambda: [send]))

    def sample() -> None:
        if not events and wall[0] >= first:
            events.extend([
                {"name": "sw_notification_shown", "tag": "therapy-answer-available",
                 "url": _ANSWER_URL, "received_at": first},
                _answer_push_receipt(first * 1_000, first),
            ])
        if second is not None and len(events) == 2 and wall[0] >= second:
            events.append(_answer_push_receipt(second * 1_000, second))

    def advance(interval: float) -> None:
        wall[0] += interval
        sample()

    sample()
    monkeypatch.setattr(push, "time", SimpleNamespace(
        time=lambda: wall[0], monotonic=lambda: wall[0] - 100, sleep=advance,
    ))

    def no_native_notification(_page: Page, *, deadline: float, exact_url: str) -> None:
        return None

    monkeypatch.setattr(push, "shown_answer_notification", no_native_notification)
    shown, receipts, sends = push._observe_t1_push(  # pyright: ignore[reportPrivateUsage]
        cast("Page", object()), events, _ANSWER_URL, cursor, generated_at=start, after_ordinal=1,
    )
    assert len(receipts) == expected
    assert math.isclose(wall[0], cutoff)
    assert (shown is not None) == (expected != 0)
    assert sends == [send]


def _fake_clock_sample(
    monkeypatch: pytest.MonkeyPatch, log: Path, server_stamp: str, *, host_before: float = 101.0,
) -> Callable[[float], lifecycle.HostTimeBounds]:
    def sample() -> Generator[float]:
        yield host_before
        assert order == ["response", "log"]
        yield host_before + 0.004

    order: list[str] = []
    times = sample()

    class ClockCursor:
        def __init__(self, path: Path) -> None:
            assert path == log

        def __enter__(self) -> ClockCursor:
            return self

        def __exit__(self, *_exc: object) -> None:
            pass

        def wait_for_fields(self, fields: dict[str, object], *, timeout: float) -> ServerEvent:
            assert order == ["response"]
            assert timeout > 0
            assert fields == {
                "event.name": "api.request", "http.route": "/api/crisis-resources",
                "operation": "GET", "outcome": "success",
            }
            order.append("log")
            return ServerEvent(1, {**fields, "timestamp": server_stamp})

    @contextmanager
    def urlopen(url: str, *, timeout: float) -> Generator[SimpleNamespace]:
        assert url == f"{_ORIGIN}/api/crisis-resources"
        assert timeout > 0
        yield SimpleNamespace(read=lambda: b"{}")
        order.append("response")

    with monkeypatch.context() as sampling:
        sampling.setattr(lifecycle, "time", SimpleNamespace(time=lambda: next(times)))
        sampling.setattr(lifecycle, "ServerEventCursor", ClockCursor)
        sampling.setattr(urllib.request, "urlopen", urlopen)
        return lifecycle.measure_server_clock(_ORIGIN, log)


def test_measured_clock_uncertainty_does_not_extend_the_proven_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    on_host = _fake_clock_sample(monkeypatch, tmp_path / "server.log", "1970-01-01T00:01:40.800Z")
    generation = on_host(99.8)
    assert math.isclose(generation.earliest, 99.999)
    assert math.isclose(generation.latest, 100.005)
    assert generation.receipt_within(129.9, 129.9, budget_s=30) is True
    assert generation.receipt_within(130.002, 130.002, budget_s=30) is None
    assert generation.receipt_within(100.001, 130.002, budget_s=30) is False


def _assert_clock_void(error: BaseException, stdout: str) -> None:
    result = gate_void.certify([
        gate_void.PhaseOutcome("setup", False, False, False, None),
        gate_void.PhaseOutcome("call", True, False, False, error),
        gate_void.PhaseOutcome("teardown", False, False, False, None),
    ], stdout)
    assert result.certified, result.refusal
    assert result.declaration is not None
    assert result.declaration.kind == "precondition"
    assert "clock uncertainty" in result.declaration.reason
    assert result.declaration.record.is_file()


@pytest.mark.parametrize(
    ("stamp", "send_outcome", "expected"),
    [
        (99.99, "success", "RED"), (100.002, "success", "VOID"),
        (101.0, "success", "PASS"), (130.002, "success", "VOID"),
        (130.02, "success", "RED"), (130.002, "error", "RED"),
    ],
    ids=["early", "ambiguous-start", "in-window", "ambiguous-end", "late", "failed-send"],
)
def test_t1_receipt_clock_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    stamp: float, send_outcome: str, expected: str,
) -> None:
    wall = [99.0]
    log = tmp_path / "server.log"
    on_host = _fake_clock_sample(
        monkeypatch, log, "1970-01-01T00:01:42.800Z", host_before=103.0,
    )
    reply: JsonRecord = {"turn_id": "turn", "trace_id": "trace", "span_id": "span"}
    started = ServerEvent(1, {**reply, "event.name": "llm.attempt_started", "operation": "reply"})
    archived = ServerEvent(2, {"event.name": "voice.reply_archived", "timestamp": "1970-01-01T00:01:39.800Z"})
    terminal = ServerEvent(3, reply)
    sent = ServerEvent(4, {
        "event.name": "voice.answer_push", "outcome": send_outcome, "timestamp": "1970-01-01T00:01:41Z",
    })
    events: list[dict[str, object]] = []

    def advance(interval: float) -> None:
        wall[0] += interval
        if not events and wall[0] >= stamp:
            events.extend([
                _answer_push_receipt(stamp * 1_000, stamp),
                {"name": "sw_notification_shown", "tag": "therapy-answer-available",
                 "url": _ANSWER_URL, "received_at": stamp},
            ])

    class ReplyCursor:
        def __init__(self, path: Path) -> None:
            assert path == log

        def __enter__(self) -> ReplyCursor:
            return self

        def __exit__(self, *_exc: object) -> None:
            pass

        def wait_for_fields(self, _fields: JsonRecord, *, timeout: float) -> ServerEvent:
            assert timeout > 0
            return started

        def snapshot(self) -> list[ServerEvent]:
            return [started] if wall[0] < 102.0 else [started, archived, terminal, sent]

    def wait_for_reply(*_args: object, **_kwargs: object) -> SimpleNamespace:
        advance(3.0)
        boundary = SimpleNamespace(started=started, archives=[archived], terminals=[terminal])
        return SimpleNamespace(timed_out=False, pending_drains=[], boundaries=[boundary])

    def measure(_server: str, _log: Path) -> Callable[[float], lifecycle.HostTimeBounds]:
        return on_host

    def subscribe(_page: Page, _server: str, _log: Path) -> str:
        return "https://fcm.googleapis.com/fcm/send/current"

    def gcm_witness(_page: Page, _origin: str) -> dict[str, object]:
        return {
            "app_id_prefix": f"wp:{_origin}",
            "registered_app_id_visible": True,
            "registered_app_ids": [f"wp:{_origin}/#token"],
            "connection_state": "CONNECTED",
            "gcm_connected": True,
            "visible": True,
            "diagnostics_dump_redacted": "ok",
        }

    def evaluate(expression: str) -> str | list[str]:
        return "current" if expression == "() => openSessionId" else ["turn"]

    def noop(*_args: object, **_kwargs: object) -> None:
        pass

    def no_budget(*_args: object) -> nullcontext[None]:
        return nullcontext()

    monkeypatch.setattr(gate_void, "VOID_RECORD_DIR", tmp_path)
    monkeypatch.setattr(push, "time", SimpleNamespace(time=lambda: wall[0], monotonic=lambda: wall[0], sleep=advance))
    monkeypatch.setattr(push, "ServerEventCursor", ReplyCursor)
    monkeypatch.setattr(push, "_subscribe_to_real_push", subscribe)
    monkeypatch.setattr(push, "_gcm_registration_witness", gcm_witness)
    monkeypatch.setattr(push, "_wait_for_reply_window", wait_for_reply)
    monkeypatch.setattr(push, "measure_server_clock", measure)
    monkeypatch.setattr(push, "fail_after", no_budget)
    for name in ("install_push_correlation", "start_new_conversation", "say_the_sentence",
                 "hide_page", "shown_answer_notification", "_report"):
        monkeypatch.setattr(push, name, noop)
    page = cast("Page", SimpleNamespace(evaluate=evaluate, wait_for_function=noop))

    def run() -> None:
        push.test_an_answer_that_lands_while_the_app_is_hidden_reaches_the_owner_as_a_push(
            page, _ORIGIN, log, (cast("HTTPServer", object()), events)
        )

    if expected == "VOID":
        with pytest.raises(pytest.fail.Exception) as raised:
            run()
        _assert_clock_void(raised.value, capsys.readouterr().out)
    elif expected == "RED":
        with pytest.raises(AssertionError):
            run()
        assert not list(tmp_path.glob("*.json"))
    else:
        run()
        assert '"passed": true' in capsys.readouterr().out


@pytest.mark.parametrize(
    ("endpoint", "gcm_state", "match"),
    [
        (
            "https://push.invalid/current",
            {
                "registered_app_id_visible": True,
                "connection_state": "CONNECTED",
                "gcm_connected": True,
                "visible": True,
            },
            "no usable FCM endpoint",
        ),
        (
            "https://fcm.googleapis.com/fcm/send/current",
            {
                "registered_app_id_visible": False,
                "connection_state": "CONNECTED",
                "gcm_connected": True,
                "visible": False,
            },
            "AC-8a GCM diagnostics",
        ),
        (
            "https://fcm.googleapis.com/fcm/send/current",
            {
                "registered_app_id_visible": True,
                "connection_state": "WAITING_FOR_BACKOFF",
                "gcm_connected": False,
                "visible": False,
            },
            "AC-8a GCM diagnostics",
        ),
    ],
    ids=["non-fcm-endpoint", "missing-gcm-app-id", "gcm-not-connected"],
)
def test_t1_ac8a_gcm_and_fcm_diagnostics_red_on_missing_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    endpoint: str,
    gcm_state: dict[str, object],
    match: str,
) -> None:
    log = tmp_path / "server.log"

    def subscribe(_page: Page, _server: str, _log: Path) -> str:
        return endpoint

    def gcm_witness(_page: Page, origin: str) -> dict[str, object]:
        return {"app_id_prefix": f"wp:{origin}", **gcm_state}

    def noop(*_args: object) -> None:
        pass

    monkeypatch.setattr(push, "_subscribe_to_real_push", subscribe)
    monkeypatch.setattr(push, "_gcm_registration_witness", gcm_witness)
    monkeypatch.setattr(push, "_report", noop)
    with pytest.raises(AssertionError, match=match):
        push.test_an_answer_that_lands_while_the_app_is_hidden_reaches_the_owner_as_a_push(
            cast("Page", object()), _ORIGIN, log, (cast("HTTPServer", object()), [])
        )
    out = capsys.readouterr().out
    assert '"claim": "real-fcm-subscription-and-gcm-diagnostics"' in out
    assert '"passed": false' in out


@pytest.mark.parametrize("report", ["failed", "missing", "failed-after-host-receive"])
def test_exactly_once_cannot_pass_with_an_unproved_worker_report(
    monkeypatch: pytest.MonkeyPatch, report: str,
) -> None:
    monkeypatch.setattr(discovery, "time", SimpleNamespace(time=lambda: 130.0, monotonic=lambda: 30.0))
    first = _answer_push_receipt(102_000, 102.0)
    second = _answer_push_receipt(103_000, 103.0)
    collected = [first, second] if report == "failed-after-host-receive" else [first]

    def snapshot() -> list[dict[str, object]]:
        return [{**first, "reported": True}, {**second, "reported": report == "missing"}]

    with pytest.raises(AssertionError, match="push receipt report"):
        discovery.await_the_answer_push(
            cast("Page", object()), collected, _ANSWER_URL, expires_at=130.0,
            not_before=100.0, query_native=False, read_worker_receipts=snapshot,
        )


@pytest.mark.parametrize("worker_ms", [99_999, 100_001], ids=["before-release", "after-release"])
def test_marked_push_uses_worker_receive_time_not_collector_time(
    monkeypatch: pytest.MonkeyPatch, worker_ms: int,
) -> None:
    monkeypatch.setattr(discovery, "time", SimpleNamespace(time=lambda: 130.0, monotonic=lambda: 30.0))
    receipt = _answer_push_receipt(worker_ms, 101.0)

    def snapshot() -> list[dict[str, object]]:
        return [{**receipt, "reported": True}]

    _, receipts = discovery.await_the_answer_push(
        cast("Page", object()), [receipt], _ANSWER_URL, expires_at=130.0,
        not_before=100.0, query_native=False, read_worker_receipts=snapshot,
        require_worker_after_release=True,
    )
    assert receipts == ([receipt] if worker_ms >= 100_000 else [])


@pytest.mark.parametrize(
    ("received", "expected"),
    [(101.0, "RED"), (105.0, "PASS"), (104.002, "VOID"), (133.992, "VOID"), (134.02, "RED")],
    ids=["in-transit", "before-ack", "ambiguous-start", "ambiguous-end", "late"],
)
def test_marked_push_uses_the_server_release_instant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    received: float, expected: str,
) -> None:
    wall = [100.0]

    def advance(interval: float) -> None:
        wall[0] += interval

    clock = SimpleNamespace(
        time=lambda: wall[0], monotonic=lambda: wall[0] - 100,
        sleep=advance,
    )
    log = tmp_path / "server.log"
    log.touch()
    events: list[dict[str, object]] = []
    release: JsonRecord = {
        "event.name": "test_seam", "operation": "hold_before_push_send",
        "outcome": "released", "count": 1, "pid": 42,
        "timestamp": "1970-01-01T00:01:43.800Z",
    }
    on_host = _fake_clock_sample(
        monkeypatch, log, "1970-01-01T00:01:38.800Z", host_before=99.0,
    )

    class ReleaseCursor:
        def __init__(self, path: Path) -> None:
            assert path == log

        def __enter__(self) -> ReleaseCursor:
            assert wall[0] == 100.0
            return self

        def __exit__(self, *_exc: object) -> None:
            pass

        def wait_for(self, matches: Callable[[JsonRecord], bool], *, timeout: float) -> ServerEvent:
            assert timeout == 30.0
            assert not matches({**release, "pid": 41, "incarnation": "worker"})
            assert not matches({**release, "outcome": "released_by_timeout"})
            assert matches(release)
            return ServerEvent(1, release)

    def drive(_server: str, name: str, action: str, **_kwargs: object) -> dict[str, object]:
        if name == "hold_before_push_send" and action == "release":
            assert wall[0] == 100.0
            # Main releases at host time 104; the response is delayed until 108.
            log.write_text("\n".join(map(json.dumps, [
                {**release, "pid": 41, "incarnation": "worker"}, release,
                {"event.name": "voice.answer_push_attempt", "session_id": "current"},
                {"event.name": "voice.answer_push", "session_id": "current"},
            ])) + "\n")
            events.append(_answer_push_receipt(received * 1_000, received + 0.01))
            wall[0] = 108.0
        return {"outcome": "released" if action == "release" else "armed"}

    def noop(*_args: object, **_kwargs: object) -> None:
        pass

    def measure(_server: str, _log: Path) -> Callable[[float], lifecycle.HostTimeBounds]:
        return on_host

    def subscribe(_page: Page, _server: str, _log: Path) -> str:
        return "https://push.invalid/current"

    def read_receipts() -> list[dict[str, object]]:
        return _acknowledged_pushes(events)

    def install(_page: Page, **_kwargs: object) -> Callable[[], list[dict[str, object]]]:
        return read_receipts

    def session(_page: Page) -> str:
        return "current"

    def turn(_page: Page) -> str:
        return "turn"

    def hide(_page: Page) -> tuple[object, str]:
        return object(), "test"

    def server_record(*_args: object, **_kwargs: object) -> JsonRecord:
        return {"pid": 42}

    monkeypatch.setattr(gate_void, "VOID_RECORD_DIR", tmp_path)
    monkeypatch.setattr(part9, "time", clock, raising=False)
    monkeypatch.setattr(discovery, "time", clock)
    monkeypatch.setattr(part9, "measure_server_clock", measure)
    monkeypatch.setattr(part9, "ServerEventCursor", ReleaseCursor)
    monkeypatch.setattr(part9, "drive_seam", drive)
    for name in ("await_quiescence", "open_empty_conversation", "wait_until_accepted", "_kill", "show_page"):
        monkeypatch.setattr(part9, name, noop)
    monkeypatch.setattr(part9, "_subscribe_to_real_push", subscribe)
    monkeypatch.setattr(part9, "install_push_correlation", install)
    monkeypatch.setattr(part9, "current_session_id", session)
    monkeypatch.setattr(part9, "say_one_turn", turn)
    monkeypatch.setattr(part9, "hide_page", hide)
    monkeypatch.setattr(part9, "wait_for_held", server_record)
    monkeypatch.setattr(part9, "_warm_record", server_record)
    page = cast("Page", SimpleNamespace(goto=noop, wait_for_selector=noop))

    def run() -> None:
        part9.test_a_marked_push_outlives_the_worker_that_published_its_answer(
            lambda: page, _ORIGIN, log, (cast("HTTPServer", object()), events)
        )

    if expected == "VOID":
        with pytest.raises(pytest.fail.Exception) as raised:
            run()
        _assert_clock_void(raised.value, capsys.readouterr().out)
    elif expected == "RED":
        with pytest.raises(AssertionError, match="expected one receipt after main's actual release"):
            run()
        assert not list(tmp_path.glob("*.json"))
    else:
        run()
    assert math.isclose(wall[0], 134.005)


def test_quarantine_blocks_plain_session_server_consumers(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch,
) -> None:
    contaminated: set[str] = set()
    origin = "http://127.0.0.1:8102"
    entered: list[str] = []
    cleanups: list[bool] = []

    def serve(*_args: object, **_kwargs: object) -> Generator[str]:
        try:
            yield origin
        finally:
            cleanups.append(sys.exception() is None)

    @pytest.fixture(scope="session")
    def _real_voice_server_data_dir() -> Path:
        return pytester.path

    @pytest.fixture(scope="session")
    def real_voice_server_log_path() -> Path:
        return pytester.path / "server.log"

    @pytest.fixture
    def taint() -> Callable[[], None]:
        return lambda: contaminated.add(origin)

    @pytest.fixture
    def plain_consumer(real_voice_server: str) -> None:
        entered.append(real_voice_server)

    monkeypatch.setattr(browser_fixtures, "_serve_isolated", serve)
    monkeypatch.setattr(browser_fixtures, "started_production_kinds", [])
    monkeypatch.setattr(push_correlation, "_unreconciled_origins", contaminated)
    plugin = ModuleType("server_quarantine_fixtures")
    vars(plugin).update(
        real_voice_server=browser_fixtures.real_voice_server,
        _real_voice_server_data_dir=_real_voice_server_data_dir,
        real_voice_server_log_path=real_voice_server_log_path,
        taint=taint,
        plain_consumer=plain_consumer,
    )
    vars(plugin)["pytest_runtest_setup"] = browser_fixtures.pytest_runtest_setup
    (pytester.path / "test_reuse.py").write_text(dedent("""
        def test_taint(real_voice_server, taint):
            taint()

        def test_cannot_consume(plain_consumer):
            pass

        def test_unrelated():
            pass
    """), encoding="utf-8")
    result = pytester.runpytest_inprocess("-p", "no:randomly", "-p", "no:playwright", plugins=[plugin])
    assert entered == [], "plain consumer reached a quarantined session server"
    assert cleanups == [True], "quarantine must not change normal server finalization"
    result.assert_outcomes(passed=2, errors=1)
    result.stdout.fnmatch_lines(["*cannot reuse*indeterminate*"])


class _Alarm:
    SIGALRM = 14
    ITIMER_REAL = 0

    def __init__(self) -> None:
        self.now = 0.0
        self.remaining = 0.0
        self.interval = 0.0
        self.handler: object = None

    def signal(self, _signum: int, handler: object) -> object:
        previous, self.handler = self.handler, handler
        return previous

    def getsignal(self, _signum: int) -> object:
        return self.handler

    def getitimer(self, _timer: int) -> tuple[float, float]:
        return self.remaining, self.interval

    def setitimer(
        self, _timer: int, remaining: float, interval: float = 0.0,
    ) -> tuple[float, float]:
        previous = self.remaining, self.interval
        self.remaining, self.interval = remaining, interval
        return previous

    def fire(self) -> None:
        assert self.remaining > 0, "expired watchdog was not re-armed"
        self.now += self.remaining
        self.remaining = self.interval
        assert callable(self.handler)
        self.handler(self.SIGALRM, None)


@pytest.fixture
def fake_alarm(monkeypatch: pytest.MonkeyPatch) -> _Alarm:
    alarm = _Alarm()
    monkeypatch.setattr(deadline, "signal", alarm)
    monkeypatch.setattr(deadline, "time", SimpleNamespace(monotonic=lambda: alarm.now))
    return alarm


def test_session_playwright_start_is_intrinsically_guarded(
    fake_alarm: _Alarm, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def start() -> None:
        greenlet.greenlet(fake_alarm.fire).switch()

    monkeypatch.setattr(browser_fixtures, "sync_playwright", lambda: SimpleNamespace(start=start))
    fixture = cast("Callable[[], Generator[object]]", inspect.unwrap(browser_fixtures.playwright))
    with pytest.raises(AssertionError, match="Playwright driver startup"):
        next(fixture())


def test_session_browser_launch_is_intrinsically_guarded(fake_alarm: _Alarm) -> None:
    browser_fixture = vars(browser_fixtures).get("browser")
    assert browser_fixture is not None, "session browser launch cannot inherit the nested item hook"
    fixture = cast("Callable[[Callable[[], None]], Generator[object]]", inspect.unwrap(browser_fixture))

    def launch() -> None:
        greenlet.greenlet(fake_alarm.fire).switch()

    with pytest.raises(AssertionError, match="browser launch"):
        next(fixture(launch))


@pytest.mark.parametrize("task_finished", [True, False], ids=["finished", "pending"])
def test_real_abort_identifies_node_phase_and_operation(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, task_finished: bool,
) -> None:
    """Run real hard exit under fd capture, with the owner parked past its handoff."""
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[3]))
    (pytester.path / "conftest.py").write_text(
        "from tests.suites.e2e.browser_fixtures import pytest_configure\n", encoding="utf-8",
    )
    (pytester.path / "test_handoff.py").write_text(dedent(f"""
        import asyncio
        import os
        from types import SimpleNamespace

        import greenlet
        from tests.suites.unit.test_e2e_browser_harness import _Alarm
        from tests.utils import deadline

        def test_nested_operation(monkeypatch):
            alarm = _Alarm()
            monkeypatch.setattr(deadline, "signal", alarm)
            monkeypatch.setattr(deadline, "time", SimpleNamespace(monotonic=lambda: alarm.now))
            loop = asyncio.new_event_loop()
            owner = greenlet.getcurrent()

            async def command():
                if {task_finished!r}:
                    alarm.fire()
                    loop.call_soon(before_handoff)
                else:
                    await loop.create_future()

            def before_handoff():
                assert task.done() is {task_finished!r}
                if not {task_finished!r}:
                    alarm.fire()
                alarm.fire()
                os._exit(2)  # A broken handoff guard must fail this probe without hanging it.

            def _sync():
                nonlocal task
                task = loop.create_task(command())
                task.add_done_callback(lambda _: owner.switch())
                if not {task_finished!r}:
                    loop.call_soon(before_handoff)
                greenlet.greenlet(loop.run_forever).switch()
                task.result()

            task = None
            with deadline.fail_after(1, "inner operation"):
                _sync()
    """), encoding="utf-8")
    result = pytester.runpytest_subprocess(
        "-p", "no:randomly", "-p", "no:playwright", "--capture=fd", timeout=30,
    )
    assert result.ret == 1
    result.stderr.fnmatch_lines(["*test_handoff.py::test_nested_operation (call)*inner operation*"])


def test_foreign_alarm_does_not_replace_our_deadline(fake_alarm: _Alarm) -> None:
    diagnostics: list[str] = []

    def report(_signum: int, _frame: object) -> None:
        diagnostics.append("foreign alarm")

    fake_alarm.handler = report
    fake_alarm.remaining = 1

    def expire_both() -> None:
        fake_alarm.fire()
        fake_alarm.fire()

    with pytest.raises(AssertionError, match="waited 2s for own deadline"), deadline.fail_after(2, "own deadline"):
        expire_both()
    assert diagnostics == ["foreign alarm"]


def test_deadline_in_event_loop_callback_is_not_swallowed(fake_alarm: _Alarm) -> None:
    loop = asyncio.new_event_loop()
    exceptions: list[dict[str, object]] = []

    def capture(_loop: asyncio.AbstractEventLoop, error: dict[str, object]) -> None:
        exceptions.append(error)

    loop.set_exception_handler(capture)

    async def entry() -> None:
        done = loop.create_future()
        loop.call_soon(fake_alarm.fire)
        loop.call_soon(done.set_result, None)
        await done

    try:
        with pytest.raises(AssertionError, match="loop callback"):
            with deadline.fail_after(1, "loop callback"):
                loop.run_until_complete(entry())
        assert exceptions == []
    finally:
        loop.close()


def test_stalled_loop_callback_reports_without_waiting_for_queued_stop(fake_alarm: _Alarm) -> None:
    loop = asyncio.new_event_loop()
    visited: list[str] = []
    exceptions: list[dict[str, object]] = []

    def log_exception(_loop: asyncio.AbstractEventLoop, data: dict[str, object]) -> None:
        exceptions.append(data)

    loop.set_exception_handler(log_exception)

    def blocked_callback() -> None:
        loop.call_soon(loop.stop)  # Deterministic escape if a mutant swallows the interrupt.
        fake_alarm.fire()
        visited.append("callback returned without unwinding")

    try:
        loop.call_soon(blocked_callback)
        with pytest.raises(AssertionError, match="blocked callback"), deadline.fail_after(1, "blocked callback"):
            loop.run_forever()
        assert visited == []
        assert exceptions == []
    finally:
        loop.close()


def test_suspended_playwright_loop_does_not_mask_sync_deadline(
    fake_alarm: _Alarm, monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop = asyncio.new_event_loop()
    stopped: list[bool] = []

    def install_loop() -> asyncio.AbstractEventLoop:
        return loop

    def schedule(_callback: object) -> None:
        stopped.append(True)

    monkeypatch.setattr(asyncio, "get_running_loop", install_loop)
    monkeypatch.setattr(loop, "call_soon_threadsafe", schedule)
    try:
        with pytest.raises(AssertionError, match="synchronous gap"), deadline.fail_after(1, "synchronous gap"):
            fake_alarm.fire()
        assert stopped == []
    finally:
        loop.close()


@pytest.mark.parametrize(
    "scenario", ["unrelated-next", "same-task", "same-task-unnamed", "different-task-context", "grace"],
)
def test_cancel_delivery_is_per_call_and_keeps_the_dispatcher(
    fake_alarm: _Alarm, scenario: str,
) -> None:
    loop = asyncio.new_event_loop()
    allowances: list[float] = []

    async def owned() -> None:
        loop.call_soon(fake_alarm.fire)
        try:
            await loop.create_future()
        except asyncio.CancelledError:
            if scenario == "different-task-context":
                raise
            if scenario in ("same-task", "same-task-unnamed"):
                task = asyncio.current_task()
                assert task is not None
                if scenario == "same-task":
                    task.cancel("independent")
                else:
                    task.cancel()
                await loop.create_future()
            allowances.append(fake_alarm.remaining)
            next_turn = loop.create_future()
            loop.call_soon(next_turn.set_result, None)
            await next_turn

    async def other() -> None:
        task = asyncio.current_task()
        assert task is not None
        if scenario == "different-task-context":
            task.cancel()
        else:
            task.cancel("independent")
        await loop.create_future()

    def _sync(operation: Callable[[], Coroutine[object, object, None]]) -> None:
        task = loop.create_task(operation())
        greenlet.greenlet(lambda: loop.run_until_complete(asyncio.wait({task}))).switch()
        task.result()

    try:
        if scenario == "unrelated-next":
            def exercise() -> None:
                _sync(owned)
                _sync(other)

            with pytest.raises(asyncio.CancelledError, match="independent"), deadline.fail_after(1, "previous call"):
                exercise()
        elif scenario == "different-task-context":
            def exercise_with_context() -> None:
                try:
                    _sync(owned)
                except asyncio.CancelledError:
                    _sync(other)

            with pytest.raises(asyncio.CancelledError) as unrelated, deadline.fail_after(1, "different task"):
                exercise_with_context()
            assert unrelated.value.args == ()
        elif scenario in ("same-task", "same-task-unnamed"):
            with pytest.raises(asyncio.CancelledError) as unrelated, deadline.fail_after(1, "same task"):
                _sync(owned)
            assert unrelated.value.args == (("independent",) if scenario == "same-task" else ())
        else:
            with pytest.raises(AssertionError, match="driver call"), deadline.fail_after(1, "driver call"):
                _sync(owned)
            assert allowances == [30]
    finally:
        loop.close()


def test_wedged_dispatcher_uses_worker_boundary_not_loop_stop(
    fake_alarm: _Alarm, monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop = asyncio.new_event_loop()
    pending: list[asyncio.Task[None]] = []

    class WorkerAborted(KeyboardInterrupt):
        """Observe the terminal path without exiting the test runner."""

    def abort(error: deadline.DeadlineExpired) -> Never:
        assert fake_alarm.now == 31
        raise WorkerAborted(str(error))

    monkeypatch.setattr(deadline, "_abort_wedged_worker", abort)

    async def stuck() -> None:
        loop.call_soon(fake_alarm.fire)
        try:
            await loop.create_future()
        except asyncio.CancelledError:
            loop.call_soon(fake_alarm.fire)
            await loop.create_future()

    def _sync() -> None:
        task = loop.create_task(stuck())
        pending.append(task)
        greenlet.greenlet(lambda: loop.run_until_complete(asyncio.wait({task}))).switch()
        task.result()

    try:
        with pytest.raises(WorkerAborted, match="wedged command"), deadline.fail_after(1, "wedged command"):
            _sync()
    finally:
        for task in pending:
            task.cancel()
        loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
        loop.close()


@pytest.mark.parametrize("case", ["already-cancelling", "next-call"])
def test_watchdog_reaches_parked_task_after_expiry_race(
    fake_alarm: _Alarm, case: str,
) -> None:
    loop = asyncio.new_event_loop()

    async def parked() -> None:
        current = asyncio.current_task()
        assert current is not None
        if case == "already-cancelling":
            current.cancel("independent")
            try:
                await loop.create_future()
            except asyncio.CancelledError:
                pass
            assert current.cancelling()
        loop.call_soon(fake_alarm.fire)
        # A deterministic fallback makes a broken watchdog RED instead of hanging.
        future = loop.create_future()
        loop.call_soon(loop.call_soon, lambda: not future.done() and future.set_result(None))
        await future

    async def completes_after_alarm() -> None:
        # Queue completion ahead of the expiry's cancellation callback.
        loop.call_soon(fake_alarm.fire)

    def _sync(operation: Callable[[], Coroutine[object, object, None]]) -> None:
        task = loop.create_task(operation())
        greenlet.greenlet(lambda: loop.run_until_complete(asyncio.wait({task}))).switch()
        task.result()

    def exercise() -> None:
        if case == "next-call":
            _sync(completes_after_alarm)
        _sync(parked)
        pytest.fail("parked operation escaped the watchdog")

    try:
        with (
            pytest.raises(AssertionError, match="waited 1s for parked operation"),
            deadline.fail_after(1, "parked operation"),
        ):
            exercise()
    finally:
        loop.close()
