"""Fail ordinary gestures with unknown frame mappings and retain the deciding input pairs."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Protocol, cast

import pytest
from playwright.sync_api import Browser, BrowserContext

# These fixtures intentionally arm before the new source epoch has an observation.
_NEW_OPENING = {
    "test_a_composer_draft_during_a_rebuild_is_kept_once",
    "test_a_hold_to_start_hands_the_press_to_one_dock",
    "test_a_press_during_graph_rebuild_resumes_capture_after_attach",
    "test_an_open_tap_is_handed_to_the_rebuilt_graph",
    "test_hands_free_toggles_once_per_click_after_a_tap_started_the_conversation",
    "test_ten_ends_each_followed_by_a_tap_to_start_keep_one_dock",
    "test_a_tap_started_and_stopped_before_the_graph_is_built_leaves_one_dock",
    "test_tapping_to_start_and_stop_across_conversations_keeps_one_dock",
    "test_a_hold_whose_track_processor_cannot_take_the_microphone_is_replayed_into_a_worklet",
    "test_a_hang_up_whose_request_never_answers_still_ends",
    "test_the_halo_starts_the_next_conversation_after_one_ends",
    "test_a_hold_whose_graph_fails_before_promotion_is_replayed_into_the_rebuilt_graph",
    "test_a_tap_held_for_the_next_graph_is_not_overwritten_by_another_tap",
    "test_native_pre_attach_press_keeps_only_its_source_input",
}
_SUSPENDED = {
    "test_a_microphone_that_ends_mid_hold_is_never_sent_as_complete",
    "test_a_composer_draft_whose_audio_stops_arriving_is_still_kept",
    "test_a_timed_worklet_stop_releases_its_clone_without_a_render_or_worker_reply",
    "test_a_graph_failure_during_a_silent_hold_is_visible_and_not_sent_empty",
}


class _BindingHost(Protocol):
    def expose_binding(
        self, name: str, callback: Callable[[object, dict[str, Any]], None]
    ) -> object: ...


class _ItemRequest(Protocol):
    @property
    def node(self) -> pytest.Item: ...


def unexpected_mappings(
    test: str, mappings: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    name = test.split("::")[-1].split("[")[0]
    bad: list[dict[str, Any]] = []
    for row in mappings:
        if row.get("mappingValid"):
            continue
        reason = row.get("reason")
        if reason == "frame-opening-unobserved" and name in _NEW_OPENING:
            continue
        if reason == "frame-pair-unobserved" and name in _SUSPENDED:
            continue
        bad.append(row)
    return bad


def frame_guard_source(path: Path, body: bytes | str) -> bytes | str:
    if path.name != "frame-clock.js":
        return body
    source = body.decode() if isinstance(body, bytes) else body
    if "capture.frame_invalid_pairs" in source:
        return body
    if "#invalidSources" in source:
        source = source.replace("      this.#invalidSources.add(sourceEpoch);", """      this.#invalidSources.add(sourceEpoch);
      performance.mark('capture.frame_invalid_pairs', {detail:{stage:'observe',epoch:this.epoch,
        rejected:{sourceEpoch,endFrame,arrivedMs,length},previous}});""")
        snapshot = """
      performance.mark('capture.frame_invalid_pairs', {detail:{stage:'map',epoch:this.epoch,
        eventMs:typeof pending==='object'?pending.eventMs:eventMs,
        receipt:typeof frame==='number'?{markId,sourceEpoch,frame,arrivedMs}:null,
        invalid:this.#invalidSources.has(sourceEpoch),sequence:this.#sequence,
        blocks:this.#blocks.slice(-80)}});
      if(globalThis.__frameMappingInvalid)queueMicrotask(()=>void globalThis.__frameMappingInvalid({
        pairs:performance.getEntriesByName('capture.frame_invalid_pairs').map(e=>e.detail),
        mappings:performance.getEntriesByName('capture.frame_mapping').map(e=>e.detail)}));
"""
        anchor = "if (this.#invalidSources.has(sourceEpoch) || !Number.isFinite(eventMs)) return {...result,reason:'frame-pair-inconsistent'};"
        condition, returned = anchor.split(" return ", 1)
        source = source.replace(anchor, condition + " {" + snapshot + "return " + returned + "\n}")
        for anchor in [
            "if (!Number.isSafeInteger(frame) || frame < 0 || this.#invalidSources.has(sourceEpoch)) mapping = {...result,reason:'frame-pair-inconsistent'};",
            "else if (!result.lowerKnown) mapping = {...result,reason:'frame-opening-unobserved'};",
            "if (frameLow > frameHigh) mapping = {...result,reason:'frame-pair-inconsistent'};",
        ]:
            condition, assigned = anchor.split(" mapping = ", 1)
            source = source.replace(anchor, condition + " {mapping = " + assigned + snapshot + "\n}")
        return source.encode() if isinstance(body, bytes) else source
    anchor = "      this.#invalid = true;"
    if anchor in source:
        source = source.replace(
            anchor,
            anchor
            + """
      performance.mark('capture.frame_invalid_pairs', {detail:{stage:'observe',epoch:this.epoch,
        rejected:{beforeMs,afterMs,frame},previous}});
""",
        )
    snapshot = """
      performance.mark('capture.frame_invalid_pairs', {detail:{stage:'map',epoch:this.epoch,
        eventMs:typeof pending==='object'?pending.eventMs:eventMs,
        receipt:typeof frame==='number'?{markId,sourceEpoch,frame,arrivedMs}:null,
        invalid:this.#invalid,sequence:this.#sequence,
        observations:this.#observations.slice(-80),blocks:this.#blocks.slice(-80)}});
      if(globalThis.__frameMappingInvalid)queueMicrotask(()=>void globalThis.__frameMappingInvalid({
        pairs:performance.getEntriesByName('capture.frame_invalid_pairs').map(e=>e.detail),
        mappings:performance.getEntriesByName('capture.frame_mapping').map(e=>e.detail)}));
"""
    anchor = 'if (this.#invalid || !Number.isFinite(eventMs)) return {...result, reason: "frame-pair-inconsistent"};'
    if anchor in source:
        condition, returned = anchor.split(" return ", 1)
        source = source.replace(
            anchor, condition + " {" + snapshot + "return " + returned + "\n}"
        )
    assignments = [
        "if (!Number.isSafeInteger(frame) || frame < 0) mapping = {...result, reason: 'frame-pair-inconsistent'};",
        "else if (!result.lowerKnown) mapping = {...result, reason: 'frame-opening-unobserved'};",
        "if (frameLow > frameHigh) mapping = {...result, reason: 'frame-pair-inconsistent'};",
    ]
    for anchor in assignments:
        if anchor in source:
            condition, assigned = anchor.split(" mapping = ", 1)
            source = source.replace(
                anchor, condition + " {mapping = " + assigned + snapshot + "\n}"
            )
    return source.encode() if isinstance(body, bytes) else source


@pytest.fixture(autouse=True)
def ordinary_frame_mapping_guard(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    snapshots: list[dict[str, Any]] = []
    new_context = Browser.new_context

    def observed(browser: Browser, *args: Any, **kwargs: Any) -> BrowserContext:
        context = new_context(browser, *args, **kwargs)
        cast(_BindingHost, context).expose_binding(
            "__frameMappingInvalid", lambda source, state: snapshots.append(state)
        )
        return context

    monkeypatch.setattr(Browser, "new_context", observed)
    yield
    for state in snapshots:
        bad = unexpected_mappings(cast(_ItemRequest, request).node.nodeid, state["mappings"])
        if bad:
            evidence = {
                "test": cast(_ItemRequest, request).node.nodeid,
                "unexpected": bad,
                "raw": state["pairs"],
            }
            print("ORDINARY_FRAME_MAPPING_INVALID", json.dumps(evidence), flush=True)
            pytest.fail("ordinary frame mapping invalid: " + json.dumps(evidence))
