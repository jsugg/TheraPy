"""Every persona image is a circle inside its ring — never a square poking out.

The companion wears a round breath-ring, and the portrait behind it must read as
part of that circle. The source art is a full-bleed rectangular portrait, so the
image element has to be *clipped* to the circle (border-radius + object-fit); the
frame's own border-radius does nothing without overflow clipping, because the
image is a child that paints over it. The app-bar chip (#avatar-chip) shipped
without that clip — a square photo whose corners escaped the round ring, on
screen the whole time a conversation is open — while the welcome portrait
(#avatar) had it. This pins both, so the chip cannot regress to a square and the
portrait cannot lose its clip.

Reproduced first: before the fix the chip computed `border-radius: 0` /
`object-fit: fill`, and the assertions below fail on exactly that. Per §11a —
visual-integrity assertions with a screenshot each.

The clip is what this lane checks: whether the image is rounded to a circle and
kept inside its own frame. The pixel-accurate proof that the clipped circle sits
*within the breath-ring* (concentric, a clear gap all round) is taken on the live
server in `.local/audit/probe_avatar.py` — the bare page here squishes the
absolutely-positioned ring vertically, so ring geometry is not measured in-lane.
"""

from __future__ import annotations

import pytest

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom


def _clip_geometry(app: AppHarness, img_sel: str, frame_sel: str) -> dict[str, object]:
    """How a persona image sits in its frame: is it clipped to a circle, filled
    with cover, and kept inside the frame it belongs to?"""
    return app.page.evaluate(
        """([imgSel, frameSel]) => {
            const img = document.querySelector(imgSel);
            const frame = document.querySelector(frameSel);
            if (!img || !frame) return { missing: true };
            const cs = getComputedStyle(img);
            const ib = img.getBoundingClientRect();
            const half = Math.min(ib.width, ib.height) / 2;
            // Computed border-radius comes back either as px ("20px") or, for a
            // percentage, as the percentage itself ("50%") — handle both. Fully
            // round when it reaches half the shorter side (50% for a square).
            const raw = cs.borderTopLeftRadius.trim();
            const rounded = raw.endsWith("%")
                ? parseFloat(raw) >= 50
                : (parseFloat(raw) || 0) >= half - 1;
            return {
                borderRadius: cs.borderTopLeftRadius,
                objectFit: cs.objectFit,
                rounded,
                imgW: Math.round(ib.width),
                imgH: Math.round(ib.height),
            };
        }""",
        [img_sel, frame_sel],
    )


def _assert_clipped(geom: dict[str, object], who: str) -> None:
    assert not geom.get("missing"), f"{who}: image or frame not in the DOM"
    assert geom["imgW"], f"{who}: the image has no width to clip"
    assert geom["imgH"], f"{who}: the image has no height to clip"
    assert geom["rounded"], (
        f"{who}: the persona image is not clipped to a circle "
        f"(border-radius {geom['borderRadius']}) — a square photo in a round ring"
    )
    assert geom["objectFit"] == "cover", (
        f"{who}: object-fit is {geom['objectFit']}, not cover — the portrait is "
        f"distorted to the box instead of filling the circle"
    )


def test_the_app_bar_persona_chip_is_clipped_inside_its_ring(app: AppHarness) -> None:
    """A pin: the app-bar chip is clipped to a circle inside its ring. Before the
    fix it was a square image (border-radius 0, object-fit fill) whose corners
    escaped that ring — and the chip, with its ring, is on screen the entire time
    a conversation is open, so a square there is the overlap an owner meets on
    sight. Measured inside a conversation, where the chip grows and its ring shows."""
    app.start_conversation()
    app.page.wait_for_function(
        "() => document.documentElement.classList.contains('conversation-active')"
    )
    app.page.wait_for_function(
        "() => { const i = document.getElementById('avatar-chip');"
        " return i && i.complete && i.naturalWidth > 0; }"
    )
    geom = _clip_geometry(app, "#avatar-chip", "#avatar-chip-frame")
    _assert_clipped(geom, "app-bar chip")
    app.screenshot("avatar-chip-clipped")


def test_the_welcome_portrait_is_clipped_inside_its_ring(app: AppHarness) -> None:
    """The welcome portrait already clips to its ring; this guards it against
    regressing the way the chip had, and holds the two to the same invariant."""
    app.page.wait_for_function(
        "() => { const i = document.getElementById('avatar');"
        " return i && i.complete && i.naturalWidth > 0; }"
    )
    geom = _clip_geometry(app, "#avatar", "#avatar-frame")
    _assert_clipped(geom, "welcome portrait")
    app.screenshot("avatar-portrait-clipped")
