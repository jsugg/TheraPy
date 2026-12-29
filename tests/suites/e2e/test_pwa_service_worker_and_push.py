

from playwright.sync_api import Page


def test_registered_service_worker_telemetry_handles_push_and_notification_click(
    service_worker_page: Page, e2e_server: str
) -> None:
    page = service_worker_page
    # Playwright exposes BrowserContext.service_workers only on Chromium.
    page.goto(f"{e2e_server}/")
    page.wait_for_function(
        "navigator.serviceWorker.ready.then(r => !!r.active)", timeout=20_000
    )
    page.wait_for_function("!!navigator.serviceWorker.controller", timeout=10_000)
    workers = page.context.service_workers
    assert workers, "registered service worker is not available to Playwright"
    worker = workers[0]

    shown = worker.evaluate(
        """async () => {
          const calls = [];
          const telemetry = [];
          Object.defineProperty(self.clients, "matchAll", {
            configurable: true,
            value: async () => [{postMessage: (message) => telemetry.push(message)}],
          });
          Object.defineProperty(self.registration, "showNotification", {
            configurable: true,
            value: async (title, options) => calls.push({title, options}),
          });
          let settled;
          const event = new Event("push");
          Object.defineProperties(event, {
            data: {value: {json: () => ({
              title: "TheraPy", url: "/#model", secret: "private reflection text",
            })}},
            waitUntil: {value: (promise) => { settled = Promise.resolve(promise); }},
          });
          self.dispatchEvent(event);
          await settled;
          return {calls, telemetry};
        }"""
    )
    assert shown["calls"][0]["title"] == "TheraPy"
    assert shown["calls"][0]["options"]["body"] == (
        "A reflection is available whenever you want it."
    )
    assert "private reflection text" not in str(shown)
    assert shown["telemetry"] == [
        {
            "type": "telemetry",
            "event": {"name": "push_lifecycle", "outcome": "received"},
        },
        {
            "type": "telemetry",
            "event": {"name": "push_lifecycle", "outcome": "shown"},
        },
    ]

    click = worker.evaluate(
        """async () => {
          const result = {
            closed: false, navigated: null, focused: false, telemetry: [], routes: [],
          };
          const client = {
            url: self.location.origin + "/",
            navigate: async (url) => { result.navigated = url; return client; },
            focus: async () => { result.focused = true; },
            postMessage: (message) => {
              if (message.type === "open_hash") result.routes.push(message.hash);
              else result.telemetry.push(message);
            },
          };
          Object.defineProperty(self.clients, "matchAll", {
            configurable: true, value: async () => [client],
          });
          let settled;
          const event = new Event("notificationclick");
          Object.defineProperties(event, {
            notification: {value: {
              data: {url: "/#model"}, close: () => { result.closed = true; },
            }},
            waitUntil: {value: (promise) => { settled = Promise.resolve(promise); }},
          });
          self.dispatchEvent(event);
          await settled;
          return result;
        }"""
    )
    assert click["closed"] is True
    assert click["focused"] is True
    assert click["routes"] == ["#model"]
    assert click["navigated"].endswith("/#model")
    assert click["telemetry"] == [
        {
            "type": "telemetry",
            "event": {"name": "push_lifecycle", "outcome": "clicked"},
        }
    ]


def test_notification_click_pings_the_open_signal_for_a_named_job(
    service_worker_page: Page, e2e_server: str
) -> None:
    """A push names its job, and tapping its notification reports the open.

    The chain that turns a tap into an honest ``opened`` on the check-ins
    ledger: the push carries the delivering job's id, the shown notification
    keeps it, and the click POSTs it to the open-signal endpoint. Nothing here
    guesses that a contact was seen."""
    page = service_worker_page
    page.goto(f"{e2e_server}/")
    page.wait_for_function(
        "navigator.serviceWorker.ready.then(r => !!r.active)", timeout=20_000
    )
    page.wait_for_function("!!navigator.serviceWorker.controller", timeout=10_000)
    workers = page.context.service_workers
    assert workers, "registered service worker is not available to Playwright"
    worker = workers[0]

    # The push carries the job id straight through to the shown notification.
    shown = worker.evaluate(
        """async () => {
          const calls = [];
          Object.defineProperty(self.clients, "matchAll", {
            configurable: true, value: async () => [],
          });
          Object.defineProperty(self.registration, "showNotification", {
            configurable: true,
            value: async (title, options) => calls.push({title, options}),
          });
          let settled;
          const event = new Event("push");
          Object.defineProperties(event, {
            data: {value: {json: () => ({
              title: "TheraPy", url: "/#model", job_id: "job-xyz",
            })}},
            waitUntil: {value: (promise) => { settled = Promise.resolve(promise); }},
          });
          self.dispatchEvent(event);
          await settled;
          return calls;
        }"""
    )
    assert shown[0]["options"]["data"]["job_id"] == "job-xyz"

    # Tapping that notification POSTs the open signal for exactly that job.
    click = worker.evaluate(
        """async () => {
          const posts = [];
          const realFetch = self.fetch;
          self.fetch = async (resource, options) => {
            posts.push({url: String(resource), method: options && options.method});
            return new Response("{}", {status: 200});
          };
          const client = {
            url: self.location.origin + "/",
            navigate: async () => client, focus: async () => {},
            postMessage: () => {},
          };
          Object.defineProperty(self.clients, "matchAll", {
            configurable: true, value: async () => [client],
          });
          let settled;
          const event = new Event("notificationclick");
          Object.defineProperties(event, {
            notification: {value: {
              data: {url: "/#model", job_id: "job-xyz"}, close: () => {},
            }},
            waitUntil: {value: (promise) => { settled = Promise.resolve(promise); }},
          });
          self.dispatchEvent(event);
          await settled;
          self.fetch = realFetch;
          return posts;
        }"""
    )
    opens = [
        post
        for post in click
        if post["url"].endswith("/api/proactivity/jobs/job-xyz/opened")
    ]
    assert len(opens) == 1, f"the tap did not report the open once: {click}"
    assert opens[0]["method"] == "POST"


def test_service_worker_posts_telemetry_directly_with_no_open_window(
    service_worker_page: Page, e2e_server: str
) -> None:
    page = service_worker_page
    """A push that wakes the worker with zero window clients
    must still deliver bounded diagnostics (single-event direct POST)."""
    import json

    page.goto(f"{e2e_server}/")
    active = page.evaluate(
        """async () => {
          const registrations = await navigator.serviceWorker.getRegistrations();
          await Promise.all(registrations.map((registration) => registration.unregister()));
          const registration = await navigator.serviceWorker.register("/sw.js");
          if (!registration.active) {
            const worker = registration.installing || registration.waiting;
            if (worker) {
              await new Promise((resolve, reject) => {
                const timer = setTimeout(
                  () => reject(new Error("service worker activation timed out")),
                  20_000,
                );
                worker.addEventListener("statechange", () => {
                  if (worker.state === "activated") {
                    clearTimeout(timer);
                    resolve();
                  }
                });
                if (worker.state === "activated") {
                  clearTimeout(timer);
                  resolve();
                }
              });
            }
          }
          return !!registration.active;
        }"""
    )
    assert active
    worker = page.context.service_workers[-1]

    posts = worker.evaluate(
        """async () => {
          const posts = [];
          const realFetch = self.fetch;
          self.fetch = async (resource, options) => {
            posts.push({url: String(resource), body: options && options.body});
            return new Response("{}", {status: 200});
          };
          Object.defineProperty(self.clients, "matchAll", {
            configurable: true, value: async () => [],
          });
          Object.defineProperty(self.registration, "showNotification", {
            configurable: true, value: async () => {},
          });
          let settled;
          const event = new Event("push");
          Object.defineProperties(event, {
            data: {value: {json: () => ({title: "TheraPy"})}},
            waitUntil: {value: (promise) => { settled = Promise.resolve(promise); }},
          });
          self.dispatchEvent(event);
          await settled;
          self.fetch = realFetch;
          return posts;
        }"""
    )
    assert [post["url"] for post in posts] == [
        "/api/telemetry/client",
        "/api/telemetry/client",
    ]
    batches = [json.loads(post["body"]) for post in posts]
    assert all(batch["schema_version"] == 1 for batch in batches)
    assert all(len(batch["events"]) == 1 for batch in batches)
    assert [batch["events"][0]["outcome"] for batch in batches] == [
        "received",
        "shown",
    ]


def test_http_error_shell_responses_are_not_cached_or_counted_success(
    service_worker_page: Page, e2e_server: str
) -> None:
    page = service_worker_page
    """A resolved 4xx/5xx is not shell success and is never
    cached; an ok response is cached."""
    page.goto(f"{e2e_server}/")
    page.wait_for_function(
        "navigator.serviceWorker.ready.then(r => !!r.active)", timeout=20_000
    )
    worker = page.context.service_workers[0]

    result = worker.evaluate(
        """async () => {
          const dispatchShellFetch = async (path, response) => {
            const realFetch = self.fetch;
            self.fetch = async () => response;
            let responded;
            const event = new Event("fetch");
            Object.defineProperties(event, {
              request: {value: new Request(self.location.origin + path)},
              respondWith: {value: (p) => { responded = Promise.resolve(p); }},
            });
            self.dispatchEvent(event);
            const res = await responded;
            self.fetch = realFetch;
            return res;
          };
          const errorRes = await dispatchShellFetch(
            "/error-probe.css", new Response("boom", {status: 500})
          );
          const okRes = await dispatchShellFetch(
            "/ok-probe.css", new Response("ok", {status: 200})
          );
          // cache.put runs without await on the ok path; poll briefly.
          let okCached = null;
          for (let i = 0; i < 20 && !okCached; i += 1) {
            await new Promise((r) => setTimeout(r, 100));
            okCached = await caches.match(self.location.origin + "/ok-probe.css");
          }
          const errorCached = await caches.match(
            self.location.origin + "/error-probe.css"
          );
          return {
            errorStatus: errorRes.status,
            okStatus: okRes.status,
            errorCached: !!errorCached,
            okCached: !!okCached,
          };
        }"""
    )
    assert result == {
        "errorStatus": 500,
        "okStatus": 200,
        "errorCached": False,
        "okCached": True,
    }


def test_registration_outcome_and_waituntil_rejection_are_observable(
    service_worker_page: Page, e2e_server: str
) -> None:
    page = service_worker_page
    page.goto(f"{e2e_server}/")
    page.wait_for_function(
        "navigator.serviceWorker.ready.then(r => !!r.active)", timeout=20_000
    )
    # Successful registration queues a page-side sw_lifecycle event.
    page.wait_for_function("window.telemetry.size >= 1", timeout=10_000)

    worker = page.context.service_workers[0]
    messages = worker.evaluate(
        """async () => {
          const messages = [];
          Object.defineProperty(self.clients, "matchAll", {
            configurable: true,
            value: async () => [{postMessage: (m) => messages.push(m)}],
          });
          Object.defineProperty(self.registration, "showNotification", {
            configurable: true,
            value: async () => { throw new Error("notification blocked"); },
          });
          let settled;
          const event = new Event("push");
          Object.defineProperties(event, {
            data: {value: {json: () => ({title: "TheraPy"})}},
            waitUntil: {value: (promise) => {
              settled = Promise.resolve(promise).catch(() => "rejected");
            }},
          });
          self.dispatchEvent(event);
          const outcome = await settled;
          return {outcome, events: messages.map((m) => m.event)};
        }"""
    )
    assert messages["outcome"] == "rejected"
    assert {"name": "sw_lifecycle", "outcome": "failed"} in messages["events"]
