"""A recovery store that opens late protects the messages spoken after it opens.

The client gives IndexedDB a bounded wait so a broken store cannot hang voice
admission, and degrades visibly when that wait runs out. On a busy device the
store can simply be slow: real-e2e `.e2e-tmp/g10b-ac10-8.log` logged
`IndexedDB open timed out`, then a fresh conversation carried the
"recovery unavailable" notice for the rest of the page's life although the
store was working. A late open must be adopted, not discarded: hydration runs,
the notice goes, and recordings are durable again.
"""

from __future__ import annotations

import pytest

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom

# Holds the outbox database's open `success` until the test releases it; the
# upgrade still runs natively, so only the delivery of the open is late.
HOLD_OUTBOX_OPEN = """
(() => {
  const nativeOpen = IDBFactory.prototype.open;
  let release;
  const released = new Promise((resolve) => { release = resolve; });
  window.__outboxOpenGate = { held: 0, release: () => release() };
  IDBFactory.prototype.open = function (name, ...rest) {
    const request = nativeOpen.call(this, name, ...rest);
    if (name !== "therapy-voice-outbox") return request;
    let handler = null;
    Object.defineProperty(request, "onsuccess", {
      configurable: true,
      get: () => handler,
      set: (value) => { handler = value; },
    });
    request.addEventListener("success", (event) => {
      window.__outboxOpenGate.held += 1;
      void released.then(() => handler?.call(request, event));
    });
    return request;
  };
})();
"""


def test_a_recovery_store_that_opens_after_the_wait_is_adopted(
    app: AppHarness,
) -> None:
    """Observation window: from the late open's delivery until hydration settles
    (bounded by the 10 s wait below), after the client has already degraded."""
    app.page.add_init_script(HOLD_OUTBOX_OPEN)
    app.reopen()

    app.page.wait_for_function(
        "() => audioTurnOutboxHydrationState === 'failed'", timeout=10000
    )
    assert app.page.evaluate("() => window.__outboxOpenGate.held") == 1, (
        "the outbox open did not succeed natively, so this is not a slow store"
    )
    app.page.evaluate("() => ensureAudioTurnAdmissionNotice()")
    assert app.page.locator("[data-voice-recovery-unavailable]").count() == 1, (
        "the degraded client did not tell the owner recordings are unprotected"
    )

    app.page.evaluate("() => window.__outboxOpenGate.release()")

    app.page.wait_for_function(
        "() => audioTurnOutboxHydrationState === 'ready'", timeout=10000
    )
    assert app.page.evaluate("async () => (await audioTurnStorageDatabase) !== null"), (
        "hydration recovered without the late database"
    )
    assert app.page.locator("[data-voice-recovery-unavailable]").count() == 0, (
        "the owner is still told recordings are unprotected after the store opened"
    )
