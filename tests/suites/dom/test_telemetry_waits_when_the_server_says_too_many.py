"""A refused telemetry batch waits before it is offered again.

Real-e2e (loss hunt 2 run 20, `.e2e-tmp/real-voice-w6qjt8gd/server.log`): one
page posted `/api/telemetry/client` about 190 times a second and drew 9 019
`429` answers. A failed flush kept its batch queued, and the flush's own
`finally` started the next one at once whenever a batch was still waiting, so a
server saying "too many" was answered with more, as fast as the network allowed.
"""

from __future__ import annotations

import pytest

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom


def test_a_refused_batch_is_not_resent_in_a_tight_loop(app: AppHarness) -> None:
    """Observation window: 500 ms after one full batch meets a 429.

    Not a sync wait — nothing is being waited for; it is the window in which
    the absence of a retry storm is asserted. A loop at network speed posts
    hundreds of times in it; a client that waits posts once.
    """
    posts = app.page.evaluate(
        """async () => {
          let posts = 0;
          const real = window.fetch;
          window.fetch = (url, init) => {
            if (!String(url).includes("/api/telemetry/client")) return real(url, init);
            posts += 1;
            // Past this the loop is proven; answering lets a storm end, since
            // a 429 that resolves at once starves the page's own timers.
            if (posts > 100) return real(url, init);
            return Promise.resolve(new Response("{}", {
              status: 429, headers: { "Retry-After": "5" },
            }));
          };
          try {
            for (let index = 0; index < 25; index += 1) {
              window.telemetry.enqueue({ name: "transport_probe", outcome: "success" });
            }
            await new Promise((resolve) => setTimeout(resolve, 500));
            return posts;
          } finally {
            window.fetch = real;
          }
        }"""
    )

    assert isinstance(posts, int)
    assert 1 <= posts <= 2, f"a refused batch was offered {posts} times in 500 ms"
