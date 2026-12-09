"""Wait on page state that can only be read asynchronously.

`Page.wait_for_function` treats a returned Promise as truthy, so an `async`
predicate ends the wait on its first poll whatever it would resolve to. This
evaluates the predicate in the page until it resolves truthy, and raises the
same `TimeoutError` a timed-out `wait_for_function` would.
"""

from __future__ import annotations

from typing import Final

from playwright.sync_api import Page
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

# Match Playwright's default action timeout for browser commands with no native timeout.
BROWSER_COMMAND_TIMEOUT_MS: Final = 30_000
BROWSER_COMMAND_TIMEOUT_S: Final = BROWSER_COMMAND_TIMEOUT_MS / 1_000

_POLL_MS = 25

_LOOP = """async ([source, arg, timeoutMs, pollMs]) => {
  const predicate = (0, eval)(`(${source})`);
  const deadline = performance.now() + timeoutMs;
  while (true) {
    if (await predicate(arg)) return true;
    if (performance.now() >= deadline) return false;
    await new Promise((resolve) => setTimeout(resolve, pollMs));
  }
}"""


def wait_for_async_predicate(
    page: Page, predicate: str, arg: object = None, *, timeout: float
) -> None:
    """Resolve once `predicate(arg)` resolves truthy in the page, else time out."""
    if not page.evaluate(_LOOP, [predicate, arg, timeout, _POLL_MS]):
        raise PlaywrightTimeoutError(
            f"async page predicate stayed falsy for {timeout:.0f}ms"
        )
