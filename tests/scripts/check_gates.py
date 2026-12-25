"""Enforce the redesign's definition-of-done as executable checks.

`handoff/PROGRESS.md` tracked these as prose checkboxes and marked all fourteen
green while gate 10 was false: the server extracted waveform peaks, the client
never rendered them, and nothing noticed. Prose gates rot silently, so the ones
a script can decide are decided here.

Two kinds of check live in this file:

* **Static** — greps and file facts this script settles on its own.
* **Covered** — behaviour only a browser can judge. The script cannot run those,
  so it asserts the *test that judges them still exists*. That stops a gate
  quietly losing its coverage, and is reported as "covered by", never as proof.

Run: `python tests/scripts/check_gates.py` (wired into `make check`).
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STATIC = ROOT / "src/therapy/server/static"
E2E_DIR = ROOT / "tests/suites/e2e"
DOM_DIR = ROOT / "tests/suites/dom"

#: POSIX grep mishandles these ranges, so the detector is Python.
_EMOJI = re.compile(
    "[\U0001f300-\U0001faff\U00002600-\U000026ff"
    "\U00002700-\U000027bf\U0001f1e6-\U0001f1ff\U0000fe0f]"
)
_DIALOGS = re.compile(r"\b(?:window\.)?(?:prompt|confirm|alert)\s*\(")
#: Matches *use* of a sink, not the word. A comment explaining why innerHTML is
#: forbidden must not trip the check that forbids it.
_HTML_SINKS = re.compile(
    r"\.(?:inner|outer)HTML\s*\+?=|\.insertAdjacentHTML\s*\(|document\.write\s*\("
)
_DYNAMIC_EVAL = re.compile(r"(?<![.\w])eval\s*\(|new\s+Function\s*\(")

#: The telemetry privacy boundary (API-CONTRACT). Widening it is a review
#: decision, not a refactor, so the allowlist is pinned here too.
# The inventory this gate pins. Widening it is allowed and is meant to cost a
# deliberate edit here: the sanitizer drops anything absent from the client's
# own set, so the risk is not the size of the list but a name being added
# without anyone weighing what it carries.
_TELEMETRY_EVENTS = {
    "media_permission",
    "signaling_state",
    "ice_state",
    "data_channel_state",
    "peer_state",
    "transcript_echo_timeout",
    "playback_failure",
    "disconnect",
    "webrtc_sample",
    "sw_lifecycle",
    "shell_fetch",
    "cache_fallback",
    "cache_recovery",
    "push_lifecycle",
    # Transport transitions. Carries a state name from a closed set and nothing
    # else — no peer identity, no timing, no address.
    "transport_state",
    # One atomic health sample for a live peer connection: ICE, DTLS, SCTP and
    # data-channel states, the local candidate type, and the relay protocol.
    # Every one is a closed `Literal` in `ClientTelemetryEvent`, and the
    # validator refuses a partial sample, so the shape cannot drift open. The
    # most revealing field is `local_candidate_type` / `relay_protocol` —
    # "relay" against "host" says roughly what kind of network the owner is
    # behind, which is the point of the probe. It is a category, never an
    # address, a port, or a candidate string.
    "transport_probe",
    # A recording the client could not get to the server, by reason: timeout,
    # failed, or not recorded. Name and outcome only — no turn id, no
    # timings, and above all none of the audio or the words. It says that a
    # message did not arrive, never what was in it.
    "audio_turn_undelivered",
    # Lifecycle transitions of the client audio-capture graph: failed or
    # recovered. Name and closed outcome only — no device identity, no
    # timings, no turn id, and no audio or content.
    "audio_capture_graph",
    # How long the owner waited for the first audio of a reply, measured by the
    # peer that actually did the waiting. Carries `duration_ms`, bounded to
    # 600_000 by the schema, and an outcome. A duration is not content: it says
    # how slow the app was, not what was said to it or by whom.
    "client_ttfa",
}


@dataclass(frozen=True, slots=True)
class Result:
    ok: bool
    detail: str


def _shipped_files() -> list[Path]:
    return [
        path
        for path in STATIC.rglob("*")
        if path.suffix in {".html", ".js", ".css", ".json"} and path.is_file()
    ]


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _scan(pattern: re.Pattern[str], suffixes: set[str] | None = None) -> list[str]:
    hits: list[str] = []
    for path in _shipped_files():
        if suffixes and path.suffix not in suffixes:
            continue
        for number, line in enumerate(_read(path).splitlines(), start=1):
            if pattern.search(line):
                hits.append(f"{path.relative_to(ROOT)}:{number}")
    return hits


@cache
def _browser_test_names() -> frozenset[str]:
    """Every test function the e2e and DOM lanes define.

    Deliberately a lookup over the directory rather than one pinned file: a
    behavioural gate cares that its test still exists, not which module holds
    it, so moving a browser test must not quietly take a gate's coverage with it. Only `test_*.py` is read, and only `test_`-prefixed
    definitions count, because a test pytest will not collect is not coverage.
    """
    modules = sorted([*E2E_DIR.glob("test_*.py"), *DOM_DIR.glob("test_*.py")])
    if not modules:
        # An empty lane and a moved lane must never read the same: the first is
        # every gate losing its cover, the second is this script being wrong.
        raise FileNotFoundError(
            f"no browser modules under {E2E_DIR.relative_to(ROOT)} "
            f"or {DOM_DIR.relative_to(ROOT)}"
        )
    names: set[str] = set()
    for path in modules:
        tree = ast.parse(_read(path), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            if node.name.startswith("test_"):
                names.add(node.name)
    return frozenset(names)


def _covered_by(*test_names: str) -> Result:
    """A behavioural gate: assert its test still exists, and say so plainly."""
    defined = _browser_test_names()
    missing = [name for name in test_names if name not in defined]
    if missing:
        return Result(False, f"test(s) gone: {', '.join(missing)}")
    return Result(True, f"covered by {', '.join(test_names)}")


def _and_covered(prefix: str, *test_names: str) -> Result:
    """Join a passing static check to its behavioural cover, `ok` included.

    Splicing only `_covered_by(...).detail` into a `Result(True, ...)` drops the
    flag, so the one failure this pairing exists to catch -- the test going away
    while the markup still looks right -- was the one it could not report.
    """
    cover = _covered_by(*test_names)
    return Result(cover.ok, f"{prefix}, {cover.detail}")



# --------------------------------------------------------------------------
# Gates
# --------------------------------------------------------------------------


def gate_01_no_native_dialogs() -> Result:
    hits = _scan(_DIALOGS, {".js", ".html"})
    return Result(not hits, "zero" if not hits else f"{len(hits)}: {hits[:5]}")


def gate_02_no_emoji() -> Result:
    total = sum(len(_EMOJI.findall(_read(path))) for path in _shipped_files())
    return Result(total == 0, f"{total} emoji in shipped UI")


def gate_03_presence_on_the_ring() -> Result:
    css = _read(STATIC / "styles.css")
    states = ("offline", "connecting", "listening", "thinking", "speaking", "mic-off")
    missing = [s for s in states if f'[data-presence="{s}"] > .breath-ring' not in css]
    if missing:
        return Result(False, f"ring states without motion: {missing}")
    return _and_covered(
        "six ring states", "test_redesign_foundation_sheet_toast_and_pt_layout"
    )


def gate_04_voice_dock() -> Result:
    html = _read(STATIC / "index.html")
    required = ('id="text-toggle"', 'id="mic"', 'id="hands-free"')
    missing = [item for item in required if item not in html]
    if missing:
        return Result(False, f"dock controls missing: {missing}")
    if "language-ring" in html:
        return Result(False, "the language popup is back")
    # The wire-bracketing test this used to name went away in 25f91b5, not by
    # accident: a held turn is recorded whole client-side and bracketed by the
    # server on arrival, so `turn_hold` is the fallback path and nothing brackets
    # anything on the wire. Its replacements assert the owner-visible contract
    # -- a hold is one message, a quick tap cancels cleanly with a hint instead
    # of latching -- so the cover moves with the behaviour rather than the name.
    return _and_covered(
        "three controls, no popup",
        "test_hold_to_talk_handles_longpress_and_pointer_lifecycle",
        "test_a_held_press_through_a_pause_is_still_one_message",
        "test_a_quick_tap_cancels_with_hold_hint_and_does_not_latch",
    )


def gate_05_sessions_slideover() -> Result:
    return _covered_by("test_sessions_slideover_search_rename_delete_and_open")


def gate_06_launch_never_opens_finalized() -> Result:
    return _covered_by(
        "test_live_connection_renders_transcript_presence_and_resume_flow"
    )


def gate_07_delete_sheet_modes() -> Result:
    source = _read(STATIC / "ui/sessions.js")
    missing = [m for m in ("keep_knowledge", "remove_derived") if m not in source]
    return Result(not missing, "both modes" if not missing else f"missing {missing}")


def gate_08_memory_surface() -> Result:
    return _covered_by(
        "test_model_workspace_graph_pending_corpus_and_sovereignty",
        "test_constellation_renders_2000_nodes_without_layout_stall",
    )


def gate_09_nico_with_read_aliases() -> Result:
    for legacy_id in ("rowan", "alder"):
        if (STATIC / "avatars" / legacy_id).exists():
            return Result(False, f"avatars/{legacy_id} still present")
    manifest_path = "avatars/nico/manifest.json"
    if not (STATIC / manifest_path).is_file():
        return Result(False, "Nico's avatar pack is missing")
    aliases = 'AVATAR_ALIASES = Object.freeze({ rowan: "nico", alder: "nico" })'
    if aliases not in _read(STATIC / "companion.js"):
        return Result(False, "both retired ids must resolve to Nico")
    for path in ("index.html", "ui/i18n.js", "capture-v62/i18n.js", manifest_path):
        if "Alder" in _read(STATIC / path):
            return Result(False, f"retired display name still present in {path}")
    return Result(True, "Nico pack present with both read aliases")


def gate_10_peaks_rendered() -> Result:
    """The gate that was marked green while it was false."""
    store = _read(ROOT / "src/therapy/memory/store.py")
    if "_peaks_from_pcm" not in store:
        return Result(False, "server no longer extracts peaks")
    if '"peaks"' not in _read(ROOT / "src/therapy/server/app.py"):
        return Result(False, "the session endpoint no longer returns peaks")
    if "dataset.peaks" not in _read(STATIC / "app.js"):
        return Result(False, "the transcript drops peaks again (voice-wave.js unwired)")
    if "VoiceWave.create" not in _read(STATIC / "companion.js"):
        return Result(False, "the shared player no longer builds a waveform")
    return _and_covered(
        "extracted, returned, and rendered",
        "test_voice_turns_render_a_player_and_waveform",
    )


def gate_11_pwa_and_a11y() -> Result:
    html = _read(STATIC / "index.html")
    if "#0B0F0E" not in html and "#0b0f0e" not in html.lower():
        return Result(False, "theme-color is not ink")
    if "viewport-fit=cover" not in html:
        return Result(False, "viewport-fit=cover missing (safe areas)")
    if ":focus-visible" not in _read(STATIC / "styles.css"):
        return Result(False, "no visible focus ring")
    return _and_covered(
        "ink theme, safe areas, focus ring",
        "test_chrome_reports_pwa_installable",
        "test_redesign_foundation_sheet_toast_and_pt_layout",
    )


def gate_12_wire_unchanged() -> Result:
    app = _read(STATIC / "app.js")
    required = (
        'type: "user_text"',
        'type: "reply_language"',
        'type: "voice_replies"',
        'type: "client_ready"',
    )
    missing = [item for item in required if item not in app]
    if missing:
        return Result(False, f"data-channel messages changed: {missing}")
    return Result(True, "existing messages intact (turn_hold is additive)")


def gate_13_prototype_parity() -> Result:
    return _covered_by(
        "test_redesign_foundation_sheet_toast_and_pt_layout",
        "test_bubbles_show_language_on_change_and_the_chip_once_per_run",
    )


def gate_14_smoke() -> Result:
    return _covered_by(
        "test_companion_full_user_journey_completes_without_browser_errors"
    )


# --------------------------------------------------------------------------
# Security baseline
# --------------------------------------------------------------------------


def sec_no_html_injection_sinks() -> Result:
    hits = _scan(_HTML_SINKS, {".js"})
    return Result(not hits, "zero" if not hits else f"{len(hits)}: {hits[:5]}")


def sec_no_dynamic_evaluation() -> Result:
    hits = _scan(_DYNAMIC_EVAL, {".js"})
    return Result(not hits, "zero" if not hits else f"{len(hits)}: {hits[:5]}")


def sec_telemetry_allowlist_closed() -> Result:
    app = _read(STATIC / "app.js")
    block = re.search(r"const EVENT_NAMES = new Set\(\[(.*?)\]\)", app, re.S)
    if block is None:
        return Result(False, "the telemetry allowlist is gone")
    declared = set(re.findall(r'"([a-z_]+)"', block.group(1)))
    if declared != _TELEMETRY_EVENTS:
        added = sorted(declared - _TELEMETRY_EVENTS)
        removed = sorted(_TELEMETRY_EVENTS - declared)
        return Result(False, f"allowlist changed (added={added} removed={removed})")
    return Result(True, f"{len(declared)} events, unchanged")


def sec_snippets_are_built_not_concatenated() -> Result:
    sessions = _read(STATIC / "ui/sessions.js")
    if 'createElement("mark")' not in sessions:
        return Result(False, "the search snippet no longer builds a <mark> node")
    return _and_covered(
        "snippet built as DOM",
        "test_search_snippets_are_text_and_scoped_to_an_active_query",
    )


CHECKS: list[tuple[str, Callable[[], Result]]] = [
    ("gate 01  no native dialogs", gate_01_no_native_dialogs),
    ("gate 02  no emoji in shipped UI", gate_02_no_emoji),
    ("gate 03  presence lives on the ring", gate_03_presence_on_the_ring),
    ("gate 04  voice dock: three controls", gate_04_voice_dock),
    ("gate 05  sessions slide-over", gate_05_sessions_slideover),
    (
        "gate 06  launch never opens a finalized session",
        gate_06_launch_never_opens_finalized,
    ),
    ("gate 07  delete sheet offers both modes", gate_07_delete_sheet_modes),
    ("gate 08  memory surface", gate_08_memory_surface),
    ("gate 09  Nico with read aliases", gate_09_nico_with_read_aliases),
    ("gate 10  peaks returned and rendered", gate_10_peaks_rendered),
    ("gate 11  PWA and a11y floor", gate_11_pwa_and_a11y),
    ("gate 12  wire contract unchanged", gate_12_wire_unchanged),
    ("gate 13  prototype parity", gate_13_prototype_parity),
    ("gate 14  full journey smoke", gate_14_smoke),
    ("sec  S1  no HTML injection sinks", sec_no_html_injection_sinks),
    (
        "sec  S1  snippets built, not concatenated",
        sec_snippets_are_built_not_concatenated,
    ),
    ("sec  --  no dynamic evaluation", sec_no_dynamic_evaluation),
    ("sec  --  telemetry allowlist closed", sec_telemetry_allowlist_closed),
]


def main() -> int:
    failures = 0
    for name, check in CHECKS:
        try:
            result = check()
        except Exception as exc:  # a check that cannot run is a failed check
            result = Result(False, f"{type(exc).__name__}: {exc}")
        print(f"{'PASS' if result.ok else 'FAIL'}  {name} — {result.detail}")
        failures += 0 if result.ok else 1
    print()
    if failures:
        print(f"{failures} of {len(CHECKS)} gates failing")
        return 1
    print(f"all {len(CHECKS)} gates pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
