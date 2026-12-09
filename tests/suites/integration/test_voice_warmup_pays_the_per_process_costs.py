"""Startup pays what the first connection's voice build would otherwise pay.

Each connection builds its own Kokoro wrapper over the shared session. In a
fresh process the first such build also loads the espeak library and imports
the zip filename codec — one-time costs measured at 20-150 ms in-server, landing
on the first caller's connect path (AC-14 budget, 2026-10-09).
"""

from __future__ import annotations

import sys
from pathlib import Path

from therapy.integrations.pipecat import pipeline


def test_the_voice_warmup_leaves_espeak_loaded_and_the_codec_imported() -> None:
    pipeline.prewarm_tts()

    maps = Path("/proc/self/maps").read_text()
    assert "espeak" in maps, "the first connection would still load espeak"
    assert "encodings.cp437" in sys.modules, (
        "the first connection would still import the voices archive's codec"
    )
