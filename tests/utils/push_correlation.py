"""Correlate real service-worker receipts with answer notification identity."""

import hashlib
import sys
import time
import urllib.request
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Any, cast
from urllib.error import HTTPError

from playwright.sync_api import BrowserContext, Page, Request, Response, Route, Worker

from tests.utils.deadline import fail_after
from tests.utils.page_waits import BROWSER_COMMAND_TIMEOUT_S
from tests.utils.server_events import ServerEventCursor

_SUBSCRIPTIONS = "/api/push/subscriptions"
_unreconciled_origins: set[str] = set()
_ACCEPTED = {
    "event.name": "api.request",
    "http.route": _SUBSCRIPTIONS,
    "operation": "POST",
    "outcome": "success",
}


def _is_subscription_post(response: Response, origin: str) -> bool:
    return response.url == origin + _SUBSCRIPTIONS and response.request.method == "POST"


def _posted_endpoint(request: Request) -> str:
    payload: object = request.post_data_json
    assert isinstance(payload, dict), "push subscription POST has no JSON object"
    endpoint = cast("dict[object, object]", payload).get("endpoint")
    assert isinstance(endpoint, str), "push subscription POST has no endpoint"
    return endpoint


def subscribe_and_witness(
    page: Page,
    origin: str,
    click: Callable[[], None],
    *,
    setup_budget: Callable[[], float],
    cursor: ServerEventCursor | None = None,
) -> str:
    """Match the live browser registry to the current click's successful POST."""
    captured: list[Response] = []

    def capture(response: Response) -> None:
        if _is_subscription_post(response, origin):
            captured.append(response)

    page.on("response", capture)
    try:
        click()
        # The registration and observer share the post-click setup window, not the click's budget.
        seconds = setup_budget()
        deadline = time.monotonic() + seconds

        def remaining() -> float:
            left = deadline - time.monotonic()
            if left <= 0:
                raise AssertionError("post-click push setup deadline exhausted")
            return left

        with fail_after(seconds, "current push POST and Chrome registration"):
            if captured:
                response = captured[0]
            else:
                with page.expect_response(
                    lambda reply: _is_subscription_post(reply, origin),
                    timeout=remaining() * 1_000,
                ) as posted:
                    pass
                response = posted.value
            assert response.ok, f"push subscription POST failed: HTTP {response.status}"
            endpoint = _posted_endpoint(response.request)
            registered: object = page.evaluate(
                """async () => {
                  const reg = await navigator.serviceWorker.getRegistration();
                  return (await reg?.pushManager.getSubscription())?.endpoint ?? null;
                }"""
            )
            assert registered == endpoint, "Chrome registered endpoint does not match successful POST"
            if cursor is not None:
                accepted = cursor.wait_for_fields(_ACCEPTED, timeout=remaining())
                assert accepted.record, "subscription acceptance observer returned no record"
            return endpoint
    finally:
        page.remove_listener("response", capture)


@contextmanager
def retire_owned_push_subscriptions(
    context: BrowserContext, browser_origin: str, server_origin: str
) -> Generator[None]:
    """Record owned attempts before dispatch and refuse reuse after ambiguous retirement."""
    require_reconciled_push_origin(server_origin)
    attempted: dict[Request, str] = {}
    completed: set[Request] = set()
    url = browser_origin + _SUBSCRIPTIONS
    accepting = True

    def track(route: Route) -> None:
        request = route.request
        if request.method == "POST":
            if not accepting:
                route.abort()
                return
            attempted[request] = _posted_endpoint(request)
        route.continue_()

    def capture(response: Response) -> None:
        if response.request in attempted:
            completed.add(response.request)

    context.on("response", capture)
    try:
        try:
            # Register the interceptor before any POST can reach the server.
            with fail_after(BROWSER_COMMAND_TIMEOUT_S, "register push ownership route"):
                context.route(url, track)
            yield
        finally:
            # Keep the route until context shutdown so a late POST cannot bypass reconciliation.
            accepting = False
            primary = sys.exception()
            failures: list[Exception] = []
            terminal = attempted.keys() <= completed
            if not terminal:
                failures.append(RuntimeError("indeterminate push POST; refusing to reuse this server"))
            for endpoint in dict.fromkeys(attempted.values()):
                # subscribe() keys rows by endpoint SHA-256, even when Chrome loses the reply.
                identity = hashlib.sha256(endpoint.encode()).hexdigest()
                request = urllib.request.Request(
                    f"{server_origin}{_SUBSCRIPTIONS}/{identity}", method="DELETE"
                )
                try:
                    # Retirement is a single isolated server API round trip.
                    with urllib.request.urlopen(request, timeout=BROWSER_COMMAND_TIMEOUT_S):  # noqa: S310
                        pass
                except HTTPError as error:
                    error.close()
                    if error.code != 404:
                        failures.append(error)
                except Exception as error:
                    failures.append(error)
            if failures:
                _unreconciled_origins.add(server_origin)
                if primary is None:
                    raise RuntimeError(f"indeterminate push retirement for {server_origin}") from ExceptionGroup(
                        "could not reconcile owned push subscriptions", failures
                    )
                for error in failures:
                    primary.add_note(f"Could not reconcile an owned push subscription: {error}")
    finally:
        context.remove_listener("response", capture)


def require_reconciled_push_origin(origin: str) -> None:
    """Refuse an isolated server whose previous push subscription may still be active."""
    if origin in _unreconciled_origins:
        raise RuntimeError(f"cannot reuse {origin}: earlier push retirement is indeterminate")


def install_push_correlation(
    page: Page, *, probe_port: int, answer_tag: str,
) -> Callable[[], list[dict[str, Any]]]:
    """Install the push probe and return an independent worker-ledger reader.

    Args:
        page: Page controlled by the newly installed service worker.
        probe_port: Loopback evidence collector's port.
        answer_tag: Expected tag for answer notifications.

    Returns:
        A reader that fails if a worker changed or lost the installed ledger.

    Raises:
        AssertionError: If the page has no current shipped service worker.
    """
    context = page.context
    workers = tuple(
        worker
        for worker in context.service_workers
        if worker.url.endswith("/sw.js")
    )
    replacements: list[Worker] = []

    def notice_worker(worker: Worker) -> None:
        if worker.url.endswith("/sw.js") and worker not in workers:
            replacements.append(worker)

    context.on("serviceworker", notice_worker)
    # A replaced worker can still be listed while it terminates; only the active
    # one receives pushes, so the probe goes into every live shipped worker.
    assert workers, "the page has no live shipped service worker"
    for worker in workers:
        # Each worker installation is a separate protocol command.
        with fail_after(BROWSER_COMMAND_TIMEOUT_S, "service worker push probe installation"):
            _install_in_worker(worker, probe_port, answer_tag)

    def read_receipts() -> list[dict[str, Any]]:
        receipts: list[dict[str, Any]] = []
        for worker in workers:
            # Each ledger read takes a separate worker command acknowledgement.
            with fail_after(BROWSER_COMMAND_TIMEOUT_S, "read service worker push receipts"):
                snapshot: object = worker.evaluate("() => self.__fieldPushReceipts")
            assert isinstance(snapshot, list), "push receipt report unprovable: worker ledger is missing"
            entries = cast("list[object]", snapshot)
            for entry in entries:
                assert isinstance(entry, dict), "push receipt report unprovable: invalid worker ledger"
                receipts.append(cast("dict[str, Any]", entry))
        current = {worker for worker in context.service_workers if worker.url.endswith("/sw.js")}
        assert not replacements, "push receipt report unprovable: another service worker appeared"
        assert current == set(workers), "push receipt report unprovable: an installed worker disappeared"
        return receipts

    return read_receipts


def _install_in_worker(worker: Worker, probe_port: int, answer_tag: str) -> None:
    worker.evaluate(
        """([probePort, answerTag]) => {
          if (self.__fieldPushProbeInstalled) return;
          self.__fieldPushProbeInstalled = true;
          const receipts = self.__fieldPushReceipts = [];
          // Report the notification where the worker shows it: the page's
          // getNotifications() can miss one the OS centre has already taken.
          const nativeShow = self.registration.showNotification.bind(self.registration);
          self.registration.showNotification = async (title, options = {}) => {
            const shown = await nativeShow(title, options);
            await fetch(`http://127.0.0.1:${probePort}/`, {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                name: "sw_notification_shown",
                tag: options.tag || null,
                url: (options.data || {}).url || null,
              }),
              signal: AbortSignal.timeout(2000),
            }).catch(() => undefined);
            return shown;
          };
          self.addEventListener("push", (event) => {
            const swEventAt = Date.now();
            let payload = {};
            try { payload = event.data ? event.data.json() : {}; } catch {}
            const receipt = {
              name: "sw_push",
              outcome: "received",
              sw_event_at: swEventAt,
              payload_type: payload.type || null,
              notification_url: payload.url || null,
              session_id: payload.session_id || null,
              job_id: payload.job_id || null,
              expected_tag: payload.type === "answer_available" ? answerTag : null,
            };
            // Record delivery before attempting the independent host report.
            const witness = { ...receipt, reported: false };
            receipts.push(witness);
            event.waitUntil(fetch(`http://127.0.0.1:${probePort}/`, {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify(receipt),
              signal: AbortSignal.timeout(2000),
            }).then((response) => { witness.reported = response.ok; }, () => undefined));
          });
        }""",
        [probe_port, answer_tag],
    )
