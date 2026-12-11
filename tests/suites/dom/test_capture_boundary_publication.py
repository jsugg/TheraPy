"""A pre-attached capture must publish, even when a draft holds the same PCM."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Page, Route
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from tests.suites.dom import test_exact_capture_source_boundary as observer
from tests.suites.dom.harness import AppHarness

pytestmark = [pytest.mark.dom, pytest.mark.mstp]


@pytest.mark.parametrize("force_deadline", [False, True], ids=["publication", "deadline-draft"])
def test_a_pre_attached_capture_requires_publication(
    app: AppHarness, monkeypatch: pytest.MonkeyPatch, force_deadline: bool
) -> None:
    rewritten: list[int] = []
    if force_deadline:
        ledger = (
            Path(__file__).parents[3]
            / "src/therapy/server/static/capture-v62/turn-ledger.js"
        ).read_text()
        emission = '''      effects.push({type: "publication", ...this.#identity(a), ...a.proposal,
        pcm: readRange(source, first, end)});'''
        assert ledger.count(emission) == 1
        mutated = ledger.replace(
            emission,
            '      this.#draft(a, a.releaseUs, effects, {proved: a.proposal, reason: "deadline"});',
        )

        def force_draft(route: Route) -> None:
            rewritten.append(1)
            route.fulfill(status=200, content_type="text/javascript", body=mutated)

        app.page.route("**/capture-v62/turn-ledger.js", force_draft)

    before_cleanup: list[dict[str, object]] = []
    evaluate = Page.evaluate

    def observe_cleanup(page: Page, expression: str, arg: object = None) -> object:
        if page is app.page and expression == "() => disconnectVoice()":
            before_cleanup.append(
                cast(
                    "dict[str, object]",
                    evaluate(
                        page,
                        """() => ({
                          effects: window.__ac1Snapshot().ledgerTimeline
                            .filter(e => e.dir === 'out' && ['publication', 'draft'].includes(e.type))
                            .map(({type, reason}) => ({type, reason})),
                          runs: window.__ac1CaptureBoundarySnapshot().runs,
                        })""",
                    ),
                )
            )
        return evaluate(page, expression, arg)

    monkeypatch.setattr(Page, "evaluate", observe_cleanup)
    failure: PlaywrightTimeoutError | None = None
    try:
        observer.test_exact_capture_source_boundary(app, "pre_attached")
    except PlaywrightTimeoutError as exc:
        failure = exc

    assert len(before_cleanup) == 1, before_cleanup
    effects = before_cleanup[0]["effects"]
    expected = {"type": "draft", "reason": "deadline"} if force_deadline else {
        "type": "publication", "reason": None
    }
    assert isinstance(effects, list), before_cleanup
    assert effects, before_cleanup
    assert all(effect == expected for effect in cast("list[object]", effects)), before_cleanup
    if force_deadline:
        assert rewritten, "the native publication mutation did not run"
        assert failure is not None, "a pre-attached deadline draft completed the publication witness"
        runs = cast("list[dict[str, object]]", before_cleanup[0]["runs"])
        assert len(runs) == 1, runs
        run = runs[0]
        assert run["sourceIdsAtStart"], run
        assert run["effectType"] == "draft", run
        assert run["effectReason"] == "deadline", run
        assert run["pcmComplete"] is True, run
        assert run["done"] is False, run
    else:
        assert failure is None, failure
