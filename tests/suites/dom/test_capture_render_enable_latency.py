"""Exercise the render ledger's bounded push-to-talk enable window."""

from pathlib import Path

import pytest
from playwright.sync_api import Page

pytestmark = pytest.mark.dom

_PROBE = Path(__file__).with_name("capture_render_enable_latency.mjs")


@pytest.mark.parametrize(
    "case",
    [
        "49ms",
        "51ms",
        "opening-then-silence",
        "late-attach",
        "mid-turn",
        "not-enabled-at-press",
        "present-zero-opening",
    ],
)
def test_render_enable_latency(static_page: Page, case: str) -> None:
    _, _, source = _PROBE.read_text().split("\n", 2)
    static_page.evaluate(
        """async ({source, scenario}) => {
          const {TurnLedger} = await import('/capture-v62/turn-ledger.js');
          const assert = {
            ok(value, message) { if (!value) throw Error(message ?? 'expected a value'); },
            equal(actual, expected) {
              if (actual !== expected) throw Error(`expected ${expected}, got ${actual}`);
            },
            deepEqual(actual, expected) {
              if (actual.length !== expected.length) {
                throw Error(`expected ${expected.length} samples, got ${actual.length}`);
              }
              const at = actual.findIndex((value, index) => value !== expected[index]);
              if (at >= 0) throw Error(`sample ${at} expected ${expected[at]}, got ${actual[at]}`);
            },
          };
          new Function('TurnLedger', 'assert', 'scenario', source)(TurnLedger, assert, scenario);
        }""",
        {"source": source.replace("process.argv[2]", "scenario"), "scenario": case},
    )


@pytest.mark.parametrize("rate", [16_000, 44_100, 48_000])
@pytest.mark.parametrize(
    "case",
    [
        "wide",
        "49ms-receipt",
        "51ms-after-upper",
        "ambiguous",
        "receipt-before-render-distance",
        "short-with-receipt",
        "short-without-receipt",
        "short-with-late-receipt",
    ],
)
def test_enable_window_uses_activation_evidence(
    static_page: Page, rate: int, case: str
) -> None:
    test_render_enable_latency(static_page, f"{case}:{rate}")


@pytest.mark.parametrize("rate", [16_000, 44_100, 48_000])
@pytest.mark.parametrize("late", [False, True], ids=["proved", "late"])
def test_silent_composer_uses_the_enable_opening_proof(
    static_page: Page, rate: int, late: bool
) -> None:
    test_render_enable_latency(
        static_page, f"composer-{'late' if late else 'proved'}:{rate}"
    )
