from pathlib import Path
from typing import cast

from tests.suites.dom.capture_frame_clock_guard import (
    frame_guard_source,
    unexpected_mappings,
)


def test_an_ordinary_inconsistent_pair_is_never_exempted() -> None:
    row = {"mappingValid": False, "reason": "frame-pair-inconsistent"}
    assert unexpected_mappings(
        "test_a_press_soon_after_a_composer_draft[worklet-250]", [row]
    ) == [row]
    assert unexpected_mappings(
        "test_a_microphone_that_ends_mid_hold_is_never_sent_as_complete[suspended]",
        [row],
    ) == [row]


def test_new_epoch_and_explicit_suspension_exempt_only_their_expected_reason() -> None:
    opening = {"mappingValid": False, "reason": "frame-opening-unobserved"}
    suspended = {"mappingValid": False, "reason": "frame-pair-unobserved"}
    name = "test_a_hold_to_start_hands_the_press_to_one_dock[worklet]"
    assert unexpected_mappings(name, [opening]) == []
    assert unexpected_mappings(name, [suspended]) == [suspended]
    name = "test_a_microphone_that_ends_mid_hold_is_never_sent_as_complete[suspended]"
    assert unexpected_mappings(name, [suspended]) == []
    assert unexpected_mappings("test_an_ordinary_hold", [opening, suspended]) == [
        opening,
        suspended,
    ]


def test_the_guard_changes_only_unknown_branches_and_keeps_other_assets_identical() -> (
    None
):
    root = Path(__file__).resolve().parents[3]
    path = root / "src/therapy/server/static/capture-v62/frame-clock.js"
    source = path.read_text()
    observed = cast(str, frame_guard_source(path, source))
    assert observed.count("performance.mark('capture.frame_invalid_pairs'") == 5
    assert observed.count("queueMicrotask") == 4
    assert frame_guard_source(path, observed) == observed
    assert frame_guard_source(path.with_name("capture-graph.js"), source) == source
    assert frame_guard_source(path, source.encode()) == observed.encode()
