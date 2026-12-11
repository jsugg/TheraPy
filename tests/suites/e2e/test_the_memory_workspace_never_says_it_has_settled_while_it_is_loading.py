"""`aria-busy` on the memory lists must cover every load, not just the first.

The memory workspace rebuilds its two lists by replacing them outright, and it
says so itself: *"reloading here does not update the lists — it throws them away
and builds them again, taking whatever the owner had open in them along"*
(`app.js`, `loadWorkspace`). `aria-busy` is the one signal that says whether that
is happening, and the comment beside it calls it the single answer to "is this
ready" for the transcript, the conversations list and these lists alike.

Three separate gestures start a load and **none of them awaits it** — opening the
workspace (`setWorkspaceVisible`), tapping a type star on the constellation, and
tapping a filter chip. `aria-busy` is a plain boolean, so whichever load finishes
first removes it on behalf of all of them. The workspace then reads as settled
while a rebuild is still in flight, and when that rebuild lands it discards
whatever the reader had opened in the meantime.

**This test asserts the contract, not the symptom.** The symptom — an inline claim
editor vanishing between being opened and being typed into — is real and has cost
several gate runs, but it needs the late rebuild to land inside a window a few
hundred milliseconds wide, so it reproduces about one shard round in six. The
contract is broken just as thoroughly on the runs where nothing visible goes
wrong, and it can be read off a single run with no timing luck at all.

**How a load's life is observed (G-17).** Not by its first request, which is the
mistake the first draft of this test made: `/api/graph` is only the *first* of the
four calls a load makes, and a load that has answered it is still very much
running. What marks a load as done with the lists is its own last act —
`renderStoredCounts`, which rewrites `#stored-counts` immediately before
`loadWorkspace` returns. So one `MutationObserver` — one, for the reason given at
`_WATCH` — watches both of these from before any load can start, and writes a
single ordered event log on the page's own clock:

- `#model-nodes`, attributes: `aria-busy` set → `busy`, removed → `settled`;
- `#stored-counts`, childList: a load reaching its final step → `finished`.

A `finished` that arrives when the last thing the workspace said was `settled` is
the defect, exactly and without inference: work on the lists continued after they
reported they were done. Nothing is patched, faked or stubbed to see it — both are
standard browser instruments watching the real page talk to the real server.

**Liveness (G-8), and why it is asserted first.** If only one load is ever
running there is no window in which the boolean could lie, and the test would pass
without having examined anything. So the run must first show that **two loads had
already started when the lists first announced they were ready** — judged against
that announcement rather than against another load's request, for the same reason
the load's life is not its request. All three event kinds must also be present, or
the watcher did not see both targets. Without either, the run is inconclusive and
says so rather than passing.

**What reddens this (G-8).** The deciding values are printed before they are
asserted on: the load intervals, which loads were running at the all-clear, and
the whole ordered event log with the offending events named.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, cast
from urllib.parse import urlsplit

import pytest
from playwright.sync_api import expect

if TYPE_CHECKING:
    from playwright.sync_api import APIResponse, Page, Request, Response, Route

pytestmark = pytest.mark.e2e

#: How long the workspace is given to open and to stop reporting itself busy.
#: Generous on purpose: this test is not about how long a load takes.
_SETTLE_CEILING_MS = 30_000

_GRAPH_LOAD = "/api/graph"
_DEFAULT_GRAPH_QUERY = ""
_PROPOSED_GRAPH_QUERY = "status=proposed"

#: **One** observer over both targets, installed before the first load can start.
#:
#: One and not two, because the ordering is the whole assertion. A callback is
#: delivered as a microtask *after* the task that mutated the DOM, so two
#: observers report in registration order rather than in the order the page
#: actually did things — and `renderStoredCounts` and the `finally` that clears
#: `aria-busy` run in the same task, which two observers would therefore always
#: report the wrong way round. A single observer receives one `records` array in
#: true mutation order.
#:
#: Repeated `finished` events are collapsed **within a batch only**: one
#: `renderStoredCounts` empties the element and appends to it twice, which is one
#: load finishing, but two loads finishing back to back with no attribute change
#: between them are two distinct events and collapsing those would delete the
#: evidence this test exists to collect.
_WATCH = """
() => {
  window.__events = [];
  const lists = document.getElementById("model-nodes");
  const counts = document.getElementById("stored-counts");
  if (!counts) return false;
  const watcher = new MutationObserver((records) => {
    let previous = null;
    for (const change of records) {
      let kind;
      if (change.type === "childList" && change.target === counts) {
        if (previous === "finished") continue;
        kind = "finished";
      } else if (change.type === "attributes" && change.target === lists) {
        const now = lists.getAttribute("aria-busy");
        if (change.oldValue === now) continue;
        kind = now === "true" ? "busy" : "settled";
      } else {
        continue;
      }
      previous = kind;
      window.__events.push({ kind, at: performance.now() });
    }
  });
  // Two targets, one observer: that is what puts the records in the order the
  // page produced them rather than the order the observers were created in.
  watcher.observe(lists, {
    attributes: true,
    attributeFilter: ["aria-busy"],
    attributeOldValue: true,
  });
  watcher.observe(counts, { childList: true });
  return true;
}
"""

#: When each workspace reload asked for its first call. Used only to show how many
#: loads were already running at the all-clear, never as the load's life.
_COLLECT_LOADS = f"""
() => performance.getEntriesByType("resource")
  .filter((entry) => new URL(entry.name).pathname === {_GRAPH_LOAD!r})
  .map((entry) => ({{ started: entry.startTime, ended: entry.responseEnd }}))
"""


def _already_started(
    loads: list[dict[str, float]], events: list[dict[str, object]]
) -> list[int]:
    """Which loads had begun by the time the lists first said they were ready.

    Judged against the all-clear rather than against another load's *request*,
    for the same reason the load's life is not its request: `/api/graph` is the
    first of four calls, and two loads whose graph calls do not overlap can still
    both be running. Two or more here is the condition under which one shared
    boolean is being asked to speak for more than one load — which is the only
    condition in which it can lie.
    """
    all_clear = next(
        (cast("float", event["at"]) for event in events if event["kind"] == "settled"),
        None,
    )
    if all_clear is None:
        return []
    return [index for index, load in enumerate(loads) if load["started"] < all_clear]


def _work_after_settling(events: list[dict[str, object]]) -> list[dict[str, object]]:
    """Every `finished` whose most recent preceding state was `settled`."""
    late: list[dict[str, object]] = []
    state = "settled"
    for event in events:
        kind = event["kind"]
        if kind in {"busy", "settled"}:
            state = cast("str", kind)
            continue
        if state == "settled":
            late.append(event)
    return late


@pytest.mark.browser_process_isolated
def test_the_memory_workspace_never_says_it_has_settled_while_it_is_loading(
    full_user_journey_page: Page,
    memory_workspace_server: str,
) -> None:
    page = full_user_journey_page
    page.goto(f"{memory_workspace_server}/")
    expect(page.locator("#connect")).to_have_text(
        "Start conversation", timeout=_SETTLE_CEILING_MS
    )

    # Before anything can load, so no event can happen behind the watchers.
    watching_counts = page.evaluate(_WATCH)
    assert watching_counts, (
        "#stored-counts is not on the page, so the observer that records a load "
        "reaching its final step never attached and this run has no instrument"
    )

    deadline = time.monotonic() + _SETTLE_CEILING_MS / 1_000
    graph_requests: dict[str, Route] = {}
    responses: dict[str, APIResponse] = {}
    browser_responses: set[Request] = set()

    def remaining_ms() -> float:
        remaining = (deadline - time.monotonic()) * 1_000
        assert remaining > 0, "the overlapping workspace loads exceeded the settle ceiling"
        return remaining

    def matches_graph(url: str) -> bool:
        return urlsplit(url).path == _GRAPH_LOAD

    def record_browser_response(response: Response) -> None:
        if matches_graph(response.url):
            browser_responses.add(response.request)

    def hold_graph_response(route: Route) -> None:
        query = urlsplit(route.request.url).query
        assert query in {_DEFAULT_GRAPH_QUERY, _PROPOSED_GRAPH_QUERY}, (
            f"unexpected workspace query: {query!r}"
        )
        assert query not in graph_requests, f"duplicate workspace query: {query!r}"
        graph_requests[query] = route
        response = route.fetch(timeout=remaining_ms())
        responses[query] = response
        if query == _PROPOSED_GRAPH_QUERY:
            # Only the newest load renders the counts. Let it finish with the
            # superseded load still in flight, so "finished" is observable.
            route.fulfill(response=response)

    page.on("response", record_browser_response)
    page.route(matches_graph, hold_graph_response)
    page.locator("#more").click(timeout=remaining_ms())
    page.locator('.sheet .opt[data-id="memory"]').click(timeout=remaining_ms())
    expect(page.locator("#model-workspace")).to_be_visible(timeout=remaining_ms())
    page.locator('#graph-status-chips button[data-value="proposed"]').click(
        timeout=remaining_ms()
    )
    page.wait_for_function(
        '() => window.__events.some(event => event.kind === "finished")',
        timeout=remaining_ms(),
    )
    assert len(responses) == 2, "both graph requests must reach the response barrier"
    first_route = graph_requests[_DEFAULT_GRAPH_QUERY]
    busy = page.locator("#model-nodes").get_attribute("aria-busy", timeout=remaining_ms())
    assert first_route.request not in browser_responses, (
        "the first graph response reached the browser before its explicit release"
    )
    assert busy == "true", "the lists reported ready with the first graph response still held"
    first_route.fulfill(response=responses[_DEFAULT_GRAPH_QUERY])
    page.unroute(matches_graph, hold_graph_response)

    expect(page.locator("#model-nodes")).not_to_have_attribute(
        "aria-busy", "true", timeout=remaining_ms()
    )
    # Read only once the page has genuinely stopped talking, so a load that
    # outlived the signal is in the log rather than still on its way. This is a
    # browser state, not a delay: nothing is slept on.
    page.wait_for_load_state("networkidle", timeout=remaining_ms())
    assert first_route.request in browser_responses, (
        "the browser never observed the first graph response after release"
    )

    loads = cast("list[dict[str, float]]", page.evaluate(_COLLECT_LOADS))
    events = cast("list[dict[str, object]]", page.evaluate("() => window.__events"))
    concurrent = _already_started(loads, events)
    late = _work_after_settling(events)

    printable = [
        {"started": round(load["started"], 1), "ended": round(load["ended"], 1)}
        for load in loads
    ]
    print(f"[busy] loads={printable}")
    print(f"[busy] loadsRunningAtTheAllClear={concurrent}")
    print(f"[busy] events={events}")
    print(f"[busy] workAfterSettling={late}")

    # Liveness first. With no overlap there is no window in which the boolean
    # could be wrong, and with no events there is no instrument — either way a
    # green result would mean only that the machine was fast today.
    assert len(loads) >= 2, (
        "the workspace made fewer than two reloads, so the two gestures did not "
        f"both start one and this run cannot say anything. Loads: {printable}"
    )
    assert len(concurrent) >= 2, (
        "fewer than two reloads had started by the time the lists first "
        "reported themselves ready, so `aria-busy` was never asked to represent "
        "more than one load and this run cannot exhibit the defect. That is "
        f"inconclusive, not a pass. Loads: {printable}, log: {events}"
    )
    recorded = {cast("str", event["kind"]) for event in events}
    assert {"busy", "settled", "finished"} <= recorded, (
        "the event log is missing one of the three kinds it is built from, so "
        f"the watcher did not see both targets and nothing below is meaningful. "
        f"Saw {sorted(recorded)}: {events}"
    )

    assert not late, (
        "a workspace load carried on rebuilding the memory lists after those "
        "lists had already reported themselves settled. `aria-busy` is the one "
        "signal the app publishes for 'is this ready', and a reader that "
        "believes it — a screen reader, or anyone reaching into a claim — is "
        "reaching into a list that is about to be thrown away and rebuilt. "
        "Nothing in `loadWorkspace` tracks how many loads are in flight, so the "
        "first to finish clears the flag on behalf of all of them. Work "
        f"recorded after the all-clear: {late}. Full log: {events}"
    )
