"""Regression tests for static shell assets."""

import json
import re
import struct
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageChops, ImageDraw

from tests.utils.type_contracts import HttpTestClient


@pytest.fixture
def static_dir(repo_root: Path) -> Path:
    return repo_root / "src/therapy/server/static"


def _png_size(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"{path.name} is not a PNG"
    width, height = struct.unpack(">II", data[16:24])
    return width, height


def _call_args(source: str, open_paren: int) -> tuple[str, int]:
    """Text between a call's parentheses, and the index of the closing one."""
    depth = 0
    for index in range(open_paren, len(source)):
        depth += (source[index] == "(") - (source[index] == ")")
        if depth == 0:
            return source[open_paren + 1 : index], index
    return "", open_paren


def test_hidden_views_do_not_participate_in_layout(static_dir: Path) -> None:
    css = (static_dir / "styles.css").read_text(encoding="utf-8")

    assert re.search(r"\[hidden\]\s*\{\s*display:\s*none\s*!important\s*;", css), (
        "hidden chat panes must not flex and squeeze the history transcript"
    )


def test_shell_cache_is_bumped_after_static_shell_fix(static_dir: Path) -> None:
    service_worker = (static_dir / "sw.js").read_text(encoding="utf-8")

    assert "therapy-shell-v2" not in service_worker


def test_redesign_foundation_assets_are_wired(static_dir: Path) -> None:
    html = (static_dir / "index.html").read_text(encoding="utf-8")
    css = (static_dir / "styles.css").read_text(encoding="utf-8")
    tokens = (static_dir / "ui/tokens.css").read_text(encoding="utf-8")
    service_worker = (static_dir / "sw.js").read_text(encoding="utf-8")

    assert html.index("/ui/tokens.css") < html.index("/styles.css")
    assert html.index("/ui/sheet.js") < html.index("/capture-v62/bootstrap.js")
    assert html.index("/ui/toast.js") < html.index("/capture-v62/bootstrap.js")
    for asset in (
        "/ui/tokens.css",
        "/ui/sheet.js",
        "/ui/toast.js",
        "/ui/fonts/inter-latin.woff2",
        "/ui/fonts/newsreader-latin.woff2",
    ):
        assert asset in service_worker, f"offline shell missing {asset}"

    for token in (
        "--ink-000: #0B0F0E",
        ':root[data-persona="luna"]',
        ':root[data-persona="nico"]',
        "prefers-reduced-motion: reduce",
    ):
        assert token in tokens
    assert ":focus-visible" in css
    assert "window.Sheet" in (static_dir / "ui/sheet.js").read_text(encoding="utf-8")
    assert "window.Toast" in (static_dir / "ui/toast.js").read_text(encoding="utf-8")


def test_shipped_static_has_no_emoji(static_dir: Path) -> None:
    emoji = re.compile(
        "[\U0001f300-\U0001faff\U00002600-\U000026ff\U00002700-\U000027bf"
        "\U0001f1e6-\U0001f1ff\U0000fe0f]"
    )
    shipped = [
        path
        for path in static_dir.rglob("*")
        if path.suffix in {".html", ".js", ".css", ".json"}
    ]

    matches = {
        str(path.relative_to(static_dir)): emoji.findall(
            path.read_text(encoding="utf-8")
        )
        for path in shipped
    }
    assert not {path: found for path, found in matches.items() if found}


def test_nico_pack_replaces_retired_packs_with_read_aliases(static_dir: Path) -> None:
    avatar_index = json.loads(
        (static_dir / "avatars/index.json").read_text(encoding="utf-8")
    )
    companion = (static_dir / "companion.js").read_text(encoding="utf-8")
    manifest_path = static_dir / "avatars/nico/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert avatar_index == {"default": "luna", "avatars": ["luna", "nico"]}
    assert (manifest["id"], manifest["name"]) == ("nico", "Nico")
    for legacy_id in ("rowan", "alder"):
        assert not (static_dir / "avatars" / legacy_id).exists()
    assert 'AVATAR_ALIASES = Object.freeze({ rowan: "nico", alder: "nico" })' in companion

    shell = _shell_urls(static_dir)
    for filename in ("manifest.json", "portrait.webp", "portrait-sm.webp"):
        assert (manifest_path.parent / filename).is_file()
        assert f"/avatars/nico/{filename}" in shell

    for path in ("index.html", "ui/i18n.js", "capture-v62/i18n.js", "avatars/nico/manifest.json"):
        assert "Alder" not in (static_dir / path).read_text(encoding="utf-8")


def test_voice_dock_replaces_legacy_mode_controls(static_dir: Path) -> None:
    html = (static_dir / "index.html").read_text(encoding="utf-8")
    app = (static_dir / "capture-v62/app.js").read_text(encoding="utf-8")
    companion = (static_dir / "companion.js").read_text(encoding="utf-8")
    service_worker = (static_dir / "sw.js").read_text(encoding="utf-8")

    for control_id in ('id="text-toggle"', 'id="mic"', 'id="hands-free"'):
        assert control_id in html
    assert 'id="speaker"' in html.split('id="composer"', maxsplit=1)[0]
    assert 'id="talk"' not in html
    assert 'id="mic-mode"' not in html
    for legacy_copy in ("Hold to talk", "Push mode", "Open mic"):
        assert legacy_copy not in html + app + companion
    for module in ("/capture-v62/i18n.js", "/ui/voice-wave.js"):
        assert module in html
        assert module in service_worker
    # The dock is imported by the v62 bootstrap, so it is precached, not in the page.
    assert "./voice-dock.js" in (static_dir / "capture-v62/bootstrap.js").read_text(encoding="utf-8")
    assert "/capture-v62/voice-dock.js" in service_worker

    # UI changed; wire messages did not.
    for shape in (
        'type: "user_text"',
        'type: "reply_language"',
        'type: "voice_replies"',
        'type: "client_ready"',
    ):
        assert shape in app


def test_presence_ring_has_all_states_and_network_banner(static_dir: Path) -> None:
    html = (static_dir / "index.html").read_text(encoding="utf-8")
    css = (static_dir / "styles.css").read_text(encoding="utf-8")
    companion = (static_dir / "companion.js").read_text(encoding="utf-8")

    assert 'class="breath-ring"' in html
    assert 'id="network-banner"' in html
    for state in (
        "offline",
        "connecting",
        "listening",
        "thinking",
        "speaking",
        "mic-off",
    ):
        assert f'"{state}"' in companion
        assert f'data-presence="{state}"' in css
    assert "prefers-reduced-motion" in css


def test_memory_surface_uses_tabs_live_filters_and_bounded_constellation(
    static_dir: Path,
) -> None:
    html = (static_dir / "index.html").read_text(encoding="utf-8")
    app = (static_dir / "app.js").read_text(encoding="utf-8")
    constellation = (static_dir / "ui/constellation.js").read_text(encoding="utf-8")
    service_worker = (static_dir / "sw.js").read_text(encoding="utf-8")

    for tab in ("memories", "outreach", "data"):
        assert f'data-memory-tab="{tab}"' in html
        assert f'data-memory-panel="{tab}"' in html
    assert 'id="graph-view-toggle"' not in html
    assert 'id="graph-source"' not in html
    assert ">Apply<" not in html
    assert "MAX_STARS = 40" in constellation
    assert "nodes.slice(0, MAX_STARS)" in constellation
    assert "window.Constellation" in constellation
    assert "window.Constellation?.render" in app
    for asset in ("/ui/memory.js", "/ui/constellation.js"):
        assert asset in html
        assert asset in service_worker


@pytest.mark.parametrize("table_path", ["ui/i18n.js", "capture-v62/i18n.js"])
def test_every_locale_defines_every_string(static_dir: Path, table_path: str) -> None:
    """No locale may be missing a key the others have.

    `t()` falls back to English on a miss, so a forgotten translation ships as
    a silently English line inside an otherwise Spanish or Portuguese screen —
    it never raises and no reviewer sees it unless they read that screen in
    that language. This is the only thing that catches it.
    """
    source = (static_dir / table_path).read_text(encoding="utf-8")
    # Bounded to the table itself: the last locale otherwise runs to EOF and
    # swallows `locale:` and `once:` out of the code below it.
    table = re.search(
        r"const STRINGS = Object\.freeze\(\{\n(.*?)\n  \}\);\n", source, flags=re.S
    )
    assert table is not None, "i18n.js no longer opens with a STRINGS table"
    blocks = re.split(r"^    ([a-z]{2}): Object\.freeze\(\{$", table[1], flags=re.M)[1:]
    locales = {
        blocks[index]: set(
            re.findall(r"(?:^|[{,]\s*)([A-Za-z][A-Za-z0-9_]*):", blocks[index + 1])
        )
        for index in range(0, len(blocks), 2)
    }
    assert set(locales) == {"en", "es", "pt"}, sorted(locales)
    for keys in locales.values():
        assert {"updateReady", "refreshApp", "updateBusyNotice"} <= keys
    assert all(len(keys) > 100 for keys in locales.values()), {
        locale: len(keys) for locale, keys in locales.items()
    }
    for locale, keys in locales.items():
        if locale == "en":
            continue
        assert not locales["en"] - keys, (
            f"{locale} is missing: {sorted(locales['en'] - keys)}"
        )
        assert not keys - locales["en"], (
            f"{locale} has strings en lacks: {sorted(keys - locales['en'])}"
        )


def test_sessions_slideover_and_custom_dialogs_are_wired(static_dir: Path) -> None:
    html = (static_dir / "index.html").read_text(encoding="utf-8")
    app = (static_dir / "app.js").read_text(encoding="utf-8")
    sessions = (static_dir / "ui/sessions.js").read_text(encoding="utf-8")
    sheet = (static_dir / "ui/sheet.js").read_text(encoding="utf-8")
    service_worker = (static_dir / "sw.js").read_text(encoding="utf-8")

    for needed in (
        'id="sessions-panel"',
        'id="session-search"',
        'id="session-search-clear"',
        'id="session-count"',
        'id="session-list"',
        'id="session-new"',
    ):
        assert needed in html
    assert "/ui/sessions.js" in html
    assert "/ui/sessions.js" in service_worker
    assert "window.Sessions" in sessions
    assert "?mode=${mode}" in sessions
    assert "/finalize`" in sessions
    assert "Sheet.text" in app
    assert "window.Sheet" in sheet

    native_dialog = re.compile(r"\b(?:window\.)?(?:prompt|confirm|alert)\s*\(")
    shipped_js = "\n".join(
        path.read_text(encoding="utf-8") for path in static_dir.rglob("*.js")
    )
    assert native_dialog.search(shipped_js) is None


def test_manifest_declares_installable_png_icons(static_dir: Path) -> None:
    # Chrome only offers "Install app" with raster 192px and 512px icons; the
    # SVG-only manifest gave no install option on the phone (field test
    # 2026-07-11). A maskable icon keeps Android from framing it on white.
    manifest = json.loads(
        (static_dir / "manifest.webmanifest").read_text(encoding="utf-8")
    )
    icons = manifest.get("icons", [])
    png = {i["sizes"]: i for i in icons if i.get("type") == "image/png"}

    assert "192x192" in png, "need a 192px PNG icon"
    assert "512x512" in png, "need a 512px PNG icon"
    assert any(i.get("purpose") == "maskable" for i in icons), "need a maskable icon"

    # Every declared PNG must exist at its true size — the service worker's
    # addAll fails the whole install if any shell asset 404s, and a mislabeled
    # size defeats the installability check.
    for sizes, icon in png.items():
        path = static_dir / icon["src"].lstrip("/")
        assert path.exists(), f"missing icon {icon['src']}"
        want = tuple(int(n) for n in sizes.split("x"))
        assert _png_size(path) == want, f"{icon['src']} is not {sizes}"


def _manifest(static_dir: Path) -> dict[str, Any]:
    return json.loads((static_dir / "manifest.webmanifest").read_text(encoding="utf-8"))


def _ink(static_dir: Path) -> str:
    tokens = (static_dir / "ui/tokens.css").read_text(encoding="utf-8")
    match = re.search(r"--ink-000:\s*(#[0-9A-Fa-f]{6})", tokens)
    assert match is not None
    return match.group(1).upper()


def _shell_urls(static_dir: Path) -> set[str]:
    service_worker = (static_dir / "sw.js").read_text(encoding="utf-8")
    match = re.search(r"const SHELL = \[(.*?)\];", service_worker, re.S)
    assert match is not None
    return set(re.findall(r"[\"'](/[^\"']*)[\"']", match.group(1)))


def test_every_home_screen_icon_is_full_bleed_ink(static_dir: Path) -> None:
    # A launcher crops the icon to its own shape and the splash draws it on
    # background_color. The old icons were pre-rounded with opaque white
    # corners, so One UI showed a rounded square inside its squircle; anything
    # at the edge but the page's own ink shows as a second shape or a box.
    manifest = _manifest(static_dir)
    ink = _ink(static_dir)
    html = (static_dir / "index.html").read_text(encoding="utf-8")
    assert manifest["background_color"].upper() == ink
    assert manifest["theme_color"].upper() == ink
    assert f'<meta name="theme-color" content="{ink}">' in html

    rgb = tuple(int(ink[i : i + 2], 16) for i in (1, 3, 5))
    rasters = [i["src"] for i in manifest["icons"] if i["type"] == "image/png"]
    for src in [*rasters, "/apple-touch-icon.png"]:
        with Image.open(static_dir / src.lstrip("/")) as image:
            rgba = image.convert("RGBA")
        assert rgba.getchannel("A").getextrema() == (255, 255), (
            f"{src} has transparency"
        )
        w, h = rgba.size
        for edge in ((0, 0, w, 1), (0, h - 1, w, h), (0, 0, 1, h), (w - 1, 0, w, h)):
            colours = rgba.crop(edge).getcolors()
            assert colours is not None, f"{src} does not reach its edges in {ink}"
            assert {c for _, c in colours} == {(*rgb, 255)}, (
                f"{src} does not reach its edges in {ink}"
            )


def test_maskable_icons_keep_the_mark_inside_the_safe_zone(static_dir: Path) -> None:
    # Only a centred circle survives every launcher mask (80% across by spec).
    # Held to 64% so a circle or teardrop crop never comes near the mark, which
    # is the only thing on the icon brighter than the ground; the "any" art,
    # which reaches 72%, fails it.
    maskable = [
        i for i in _manifest(static_dir)["icons"] if i.get("purpose") == "maskable"
    ]
    assert {i["sizes"] for i in maskable} == {"192x192", "512x512"}
    for icon in maskable:
        with Image.open(static_dir / icon["src"].lstrip("/")) as image:
            luma = image.convert("L")
        w, h = luma.size
        mark = luma.point([255 if v > 100 else 0 for v in range(256)])
        zone = Image.new("L", luma.size, 0)
        r = 0.32 * w
        ImageDraw.Draw(zone).ellipse(
            (w / 2 - r, h / 2 - r, w / 2 + r, h / 2 + r), fill=255
        )
        assert mark.getbbox() is not None, f"{icon['src']} has no mark"
        assert ImageChops.subtract(mark, zone).getbbox() is None, (
            f"{icon['src']} draws outside the central 64%, where masks crop"
        )


def test_notification_badge_is_a_transparent_silhouette(static_dir: Path) -> None:
    # Android paints the badge from its alpha channel alone: the opaque app
    # icon showed as a solid square in the status bar.
    service_worker = (static_dir / "sw.js").read_text(encoding="utf-8")
    match = re.search(r'badge:\s*"([^"]+)"', service_worker)
    assert match is not None
    with Image.open(static_dir / match.group(1).lstrip("/")) as image:
        alpha = image.convert("RGBA").getchannel("A")
    assert alpha.getextrema() == (0, 255), f"{match.group(1)} is not a silhouette"
    w, h = alpha.size
    assert {
        alpha.getpixel(corner)
        for corner in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1))
    } == {0}


def test_every_icon_is_linked_and_precached(static_dir: Path) -> None:
    html = (static_dir / "index.html").read_text(encoding="utf-8")
    assert '<link rel="apple-touch-icon" href="/apple-touch-icon.png">' in html
    assert _png_size(static_dir / "apple-touch-icon.png") == (180, 180)

    service_worker = (static_dir / "sw.js").read_text(encoding="utf-8")
    badge = re.search(r'badge:\s*"([^"]+)"', service_worker)
    assert badge is not None
    icons = {i["src"] for i in _manifest(static_dir)["icons"]}
    missing = {*icons, "/apple-touch-icon.png", badge.group(1)} - _shell_urls(
        static_dir
    )
    assert not missing, f"icons the offline shell cannot show: {sorted(missing)}"


# Points and pixel ratio of every iPhone from the SE 2 to the 17 family, and of the 11s, which run the same iOS.
# From the device profiles in Xcode 26. A 12 or 13 mini draws 375x812 and scales it down to its own panel.
IPHONES = {
    (375, 667, 2), (375, 812, 3), (390, 844, 3), (393, 852, 3), (402, 874, 3), (414, 896, 2),
    (414, 896, 3), (420, 912, 3), (428, 926, 3), (430, 932, 3), (440, 956, 3),
}


def test_every_iphone_has_a_launch_picture_of_its_own_size(static_dir: Path) -> None:
    html = (static_dir / "index.html").read_text(encoding="utf-8")
    head = html.split("</head>", 1)[0]
    # iOS shows no launch picture without it.
    assert '<meta name="apple-mobile-web-app-capable" content="yes">' in head
    tags = re.findall(r'<link rel="apple-touch-startup-image"[^>]*>', head)
    # iOS 27 takes the height of Safari's window for device-height, and then uses no picture at all.
    assert not [tag for tag in tags if "height" in tag or "aspect-ratio" in tag]
    links = re.findall(
        r'media="\(device-width: (\d+)px\) and \(-webkit-device-pixel-ratio: (\d)\) and \(orientation: portrait\)"'
        r' href="/([^"]+)">', "".join(tags),
    )
    assert len(links) == len(tags) == len({link[:2] for link in links}) == len(IPHONES)
    pictures = {(int(w), int(ratio)): name for w, ratio, name in links}
    for w, h, ratio in IPHONES:
        picture = static_dir / pictures[w, ratio]
        assert _png_size(picture) == (w * ratio, h * ratio)
        assert picture.stat().st_size < 200_000, picture.name
    assert {f"launch/{file.name}" for file in (static_dir / "launch").iterdir()} == set(pictures.values())
    assert not [url for url in _shell_urls(static_dir) if url.startswith("/launch/")]


def test_launch_splash_draws_the_icon_mark_and_stays_out_of_reach(
    static_dir: Path,
) -> None:
    html = (static_dir / "index.html").read_text(encoding="utf-8")
    icon = (static_dir / "icon.svg").read_text(encoding="utf-8")
    launch = re.search(r'<div class="launch"([^>]*)>(.*?)</div>', html, re.S)
    assert launch is not None, "index.html has no launch splash"
    assert 'aria-hidden="true"' in launch.group(1)
    mark = icon.split('<g id="mark">', 1)[1].split("</g>", 1)[0]
    paths = re.compile(r'<path d="([^"]+)"')
    assert paths.findall(launch.group(2)) == paths.findall(mark), (
        "the launch mark has drifted from icon.svg's #mark"
    )


def test_focus_mode_markup_and_presence_wiring_present(static_dir: Path) -> None:
    # Phase C: the fullscreen focus overlay the companion JS drives must exist
    # in the shell (opened from the portrait), and the server-pushed-presence
    # consumer must be wired. Fast-gate insurance for the opt-in browser E2E.
    html = (static_dir / "index.html").read_text(encoding="utf-8")
    companion = (static_dir / "companion.js").read_text(encoding="utf-8")
    app = (static_dir / "app.js").read_text(encoding="utf-8")

    for needed in (
        'id="focus-mode"',
        'id="focus-exit"',
        'id="focus-avatar"',
        'id="focus-presence"',
        'id="focus-avatar-frame"',
    ):
        assert needed in html, f"index.html missing {needed}"
    # The portrait is the (keyboard-reachable) opener.
    assert re.search(r'id="avatar-frame"[^>]*role="button"', html), (
        "the portrait must be an accessible focus-mode opener"
    )
    assert "setupFocusMode" in companion, "focus-mode wiring missing"
    # Server-pushed presence must be consumed by both the companion and the app.
    assert "setServerPresence" in companion, "companion must consume server presence"
    assert "setServerPresence" in app, "app must consume server presence"


def test_client_renders_resumed_transcript_from_offer_answer(static_dir: Path) -> None:
    # The resumed transcript rides on the /api/offer answer and is rendered
    # synchronously on connect. It must not depend on the data-channel replay
    # (pipecat drops it when the channel is slow to open on mobile), nor on an
    # async fetch (that raced reconnects and live turns — review 2026-07-11).
    app_js = (static_dir / "app.js").read_text(encoding="utf-8")
    shared = (static_dir / "ui/answer-ownership.js").read_text(encoding="utf-8")

    assert "renderOfferTranscript(answer, transcript);" in app_js, (
        "connect must render the resumed transcript from the offer answer"
    )
    assert "renderHistoryOnce(answer.session_id, answer.turns" in shared, (
        "connect must render the resumed transcript from the offer answer"
    )
    assert "loadConnectHistory" not in app_js + shared, (
        "the racy async history fetch must be gone"
    )


def test_i18n_calls_substitute_every_placeholder(static_dir: Path) -> None:
    # `t()` leaves an unmatched `{name}` verbatim instead of throwing, so a
    # forgotten value ships as literal "Keep {current}" on a button — which is
    # how it survived review and was only caught in a browser. Two idioms
    # are legitimate: pass a values object, or chain .replace("{name}", …).
    i18n = (static_dir / "ui/i18n.js").read_text(encoding="utf-8")
    placeholders: dict[str, set[str]] = {}
    for key, template in re.findall(r'(\w+):\s*"((?:[^"\\]|\\.)*)"', i18n):
        names = set(re.findall(r"\{(\w+)\}", template))
        if names:
            placeholders.setdefault(key, set()).update(names)
    assert placeholders, "no templated strings found — the scan would pass vacuously"

    unsubstituted: dict[str, list[str]] = {}
    for path in sorted(static_dir.rglob("*.js")):
        source = path.read_text(encoding="utf-8")
        for call in re.finditer(r"I18n\.t\(", source):
            args, close = _call_args(source, call.end() - 1)
            quoted = re.match(r"\s*[\"'](\w+)[\"']", args)
            if quoted is None:
                continue
            key = quoted.group(1)
            needed = placeholders.get(key)
            if not needed:
                continue
            supplied = set(re.findall(r"(\w+)\s*:", args))
            # A chained .replace() substitutes just as well as a values object.
            supplied |= set(
                re.findall(r"replace\(\s*[\"']\{(\w+)\}", source[close : close + 120])
            )
            if missing := sorted(needed - supplied):
                line = source[: call.start()].count("\n") + 1
                unsubstituted[f"{path.relative_to(static_dir)}:{line} {key}"] = missing

    assert not unsubstituted, (
        f"placeholders reach the UI unsubstituted: {unsubstituted}"
    )


@pytest.mark.parametrize(
    ("script", "v62_only"),
    [
        ("app.js", ("audio_capture_backend", "audio_capture_dropout")),
        ("capture-v62/app.js", ()),
    ],
)
def test_the_client_and_the_server_agree_on_every_telemetry_event_name(
    static_dir: Path,
    script: str,
    v62_only: tuple[str, ...],
) -> None:
    """Three hand-maintained lists of the same names, pinned to each other.

    A client event name lives in three places that nothing connects: the
    client's own `EVENT_NAMES` guard in each served script, the request schema's
    `Literal`, and the `name` label of `therapy_client_events_total` in the
    metrics manifest. They fail in different directions and every one of them
    fails quietly.

    * Missing from the client set — the event is dropped in `sanitize` before it
      is ever sent, and the browser looks healthy because it is silently not
      reporting.
    * Missing from the schema — the whole *batch* is rejected at the boundary,
      so one unknown name takes every event beside it down with it.
    * Missing from the manifest — `record_metric` refuses the undeclared label
      value and returns without a word.

    None of those raises anything a person would see, and all three are one
    forgotten line during a rename. `test_metrics_manifest.py` already ties the
    server's call sites to the manifest; this ties the browser to both.
    """
    from typing import get_args

    from therapy.observability.metrics import INSTRUMENT_INDEX
    from therapy.server.schemas import ClientTelemetryEvent

    # Read off the declared label values rather than the module-private tuple
    # behind them: what the endpoint is actually held to is what `record_metric`
    # will accept, and that is this.
    manifest_names = set(
        INSTRUMENT_INDEX["therapy_client_events_total"].attributes["name"]
    )

    source = (static_dir / script).read_text(encoding="utf-8")
    declaration = re.search(r"const EVENT_NAMES = new Set\(\[(.*?)\]\)", source, re.S)
    assert declaration is not None, f"{script} no longer declares an EVENT_NAMES set"
    client_names = set(re.findall(r"\"([\w.]+)\"", declaration.group(1)))

    annotation = ClientTelemetryEvent.model_fields["name"].annotation
    schema_names = set(get_args(annotation))
    assert schema_names, f"the schema's `name` is no longer a Literal: {annotation!r}"

    expected_client_names = manifest_names.difference(v62_only)
    assert client_names == expected_client_names, (
        f"{script} and the metrics manifest disagree; "
        f"browser only: {sorted(client_names - expected_client_names)}, "
        f"manifest only: {sorted(expected_client_names - client_names)}"
    )
    assert schema_names == manifest_names, (
        "the request schema and the metrics manifest disagree; "
        f"schema only: {sorted(schema_names - manifest_names)}, "
        f"manifest only: {sorted(manifest_names - schema_names)}"
    )


def test_the_client_and_the_server_agree_on_every_telemetry_outcome(
    static_dir: Path,
) -> None:
    """The same three-way agreement, for the label that actually broke.

    Pinning the event *names* to each other closed only half the hole, and the
    half it left open is the one that bit: `therapy_client_events_total` is
    labelled by `name` AND `outcome`, and an undeclared value in either drops
    the whole observation. `transport_state` was added to all three name lists
    and its counter still read zero for three of the five states the browser
    sends, because `offline`, `connecting` and `degraded` were never declared
    as outcomes.

    That failure is quieter than the name one. This instrument declares no
    `unknown` value, so `record_metric` does not clamp — it returns, and the
    endpoint answers 200 either way. The counter simply describes a transport
    that never connects and never degrades.

    `test_metrics_manifest.py` cannot reach this: the call site passes
    `{"name": event.name, "outcome": event.outcome}`, and that test reads
    literal values out of the AST. There is no literal here to read.
    """
    from typing import get_args

    from therapy.observability.metrics import INSTRUMENT_INDEX
    from therapy.server.schemas import ClientTelemetryEvent

    manifest_outcomes = set(
        INSTRUMENT_INDEX["therapy_client_events_total"].attributes["outcome"]
    )

    source = (static_dir / "app.js").read_text(encoding="utf-8")
    declaration = re.search(r"const OUTCOMES = new Set\(\[(.*?)\]\)", source, re.S)
    assert declaration is not None, "app.js no longer declares an OUTCOMES set"
    client_outcomes = set(re.findall(r"\"([\w.]+)\"", declaration.group(1)))

    annotation = ClientTelemetryEvent.model_fields["outcome"].annotation
    schema_outcomes = set(get_args(annotation))
    assert schema_outcomes, (
        f"the schema's `outcome` is no longer a Literal: {annotation!r}"
    )

    assert client_outcomes == manifest_outcomes, (
        "the browser and the metrics manifest disagree on outcomes; "
        f"browser only: {sorted(client_outcomes - manifest_outcomes)}, "
        f"manifest only: {sorted(manifest_outcomes - client_outcomes)}"
    )
    assert schema_outcomes == manifest_outcomes, (
        "the request schema and the metrics manifest disagree on outcomes; "
        f"schema only: {sorted(schema_outcomes - manifest_outcomes)}, "
        f"manifest only: {sorted(manifest_outcomes - schema_outcomes)}"
    )


@pytest.mark.parametrize("path", ["/", "/app.js", "/sw.js", "/ui/sessions.js"])
def test_the_app_shell_is_revalidated_so_an_update_reaches_the_owner(
    client: HttpTestClient, path: str
) -> None:
    """Observation window: the response headers of one shell request.

    The shell carried an ETag and Last-Modified but no Cache-Control, so a
    browser was free to reuse a stored copy without asking: a real-Chrome
    persistent profile kept running a days-old `app.js` (`transferSize 0`,
    `deliveryType 'cache'`) after the file had changed, and the page never had
    the fix being tested. `no-cache` keeps the copy but checks it first.
    """
    response = client.get(path)

    assert response.status_code == 200
    assert "no-cache" in response.headers.get("cache-control", ""), (
        f"{path} may be served from a stale copy after an update"
    )


_VAD_ASSETS = {
    "/vendor/vad/ort.wasm.min.mjs": "text/javascript",
    "/vendor/vad/ort-wasm-simd-threaded.mjs": "text/javascript",
    "/vendor/vad/ort-wasm-simd-threaded.wasm": "application/wasm",
    "/vendor/vad/silero_vad_v6.onnx": None,
}


def _directives(policy: str) -> dict[str, list[str]]:
    parts = (directive.split() for directive in policy.split(";"))
    return {words[0].lower(): words[1:] for words in parts if words}


@pytest.mark.parametrize("path", sorted(_VAD_ASSETS))
def test_the_hands_free_vad_loads_from_this_origin(
    client: HttpTestClient, static_dir: Path, path: str
) -> None:
    """The capture worker imports the runtime, compiles its WASM and fetches the model.

    A dedicated worker takes its policy from its own script's response, and the page-thread
    fallback from the page's, so neither may forbid same-origin scripts, WASM or fetches.
    """
    response = client.get(path)

    assert response.status_code == 200
    assert response.content == (static_dir / path.lstrip("/")).read_bytes()
    content_type = _VAD_ASSETS[path]
    if content_type:
        assert response.headers["content-type"].startswith(content_type)
    for document in ("/", "/capture-v62/mic-capture-worker.js"):
        policy = _directives(client.get(document).headers.get("content-security-policy", ""))
        scripts = policy.get("script-src", policy.get("default-src"))
        if scripts is not None:
            assert "'self'" in scripts, (document, scripts)
            assert "'wasm-unsafe-eval'" in scripts, (document, scripts)
        fetches = policy.get("connect-src", policy.get("default-src"))
        if fetches is not None:
            assert "'self'" in fetches, (document, fetches)


def test_the_hands_free_vad_is_not_in_the_install(static_dir: Path) -> None:
    # Push-to-talk never needs it: the shell precaches only its 2 kB loader, and the service
    # worker keeps the 16 MB runtime and model once hands-free has fetched them.
    shell = _shell_urls(static_dir)
    assert "/capture-v62/silero-vad.js" in shell
    assert not [url for url in shell if url.startswith("/vendor/")]


def test_versioned_shell_precaches_its_update_and_account_ui(static_dir: Path) -> None:
    html = (static_dir / "index.html").read_text(encoding="utf-8")
    worker = (static_dir / "sw.js").read_text(encoding="utf-8")
    version = re.search(r'^const CACHE = "([^"]+)";$', worker, re.M)
    pin = re.search(r'<meta name="therapy-shell-version" content="([^"]+)">', html)
    assert version is not None
    assert pin is not None
    assert pin[1] == version[1]
    assert html.index("/ui/toast.js") < html.index("/ui/app-update.js")
    assert html.index("/ui/app-update.js") < html.index("/capture-v62/bootstrap.js")
    shell = worker.split("const SHELL = [", 1)[1].split("];", 1)[0]
    optional = worker.split("const OPTIONAL_SHELL = [", 1)[1].split("];", 1)[0]
    assert '"/ui/app-update.js"' in shell
    assert '"/ui/account-gate.js"' in optional


def test_shell_manifest_header_and_conditional_worker_response(client: HttpTestClient) -> None:
    shell = client.get("/")
    version = shell.headers["X-Therapy-Shell-Manifest"]
    assert re.fullmatch(r"[a-f0-9]{64}", version)
    index = client.get("/index.html")
    assert index.content == shell.content
    for path in ("/ui/i18n.js", f"/_shell/{version}/ui/i18n.js", "/sw.js"):
        response = client.get(path)
        assert response.status_code == 200
        assert response.headers["X-Therapy-Shell-Manifest"] == version
        revalidated = client.get(path, headers={"If-None-Match": response.headers["ETag"]})
        assert revalidated.status_code == 304
        assert revalidated.headers["X-Therapy-Shell-Manifest"] == version
    worker = client.get("/sw.js")
    assert worker.headers["Content-Type"].startswith("application/javascript")
    assert worker.headers["X-Content-Type-Options"] == "nosniff"
    assert worker.headers["Cache-Control"] == "no-cache"
