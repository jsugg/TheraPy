#!/usr/bin/env python3
"""Synthesise the checked-in Spanish speech fixtures, and write down their words.

A test that asserts what the recogniser heard needs to know what was said, and
that has to come from somewhere other than the recogniser. Generating the WAV
from a sentence written here makes the sentence ground truth by construction:
the audio is downstream of the text, so comparing a transcript against it tests
the recogniser rather than agreeing with it.

The sentences and the audio are kept in step by `spoken.json`, which this script
writes alongside the WAVs and which the suites read. Regenerate with:

    python3 tests/scripts/make_spoken_fixtures.py

macOS only -- `say` and `afconvert` are the synthesiser. `one_sentence_16k.wav`
is deliberately not listed: it predates this script, is checked into git, and is
depended on by several suites, so it is left exactly as it is.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

AUDIO_DIR = Path(__file__).resolve().parents[1] / "data" / "audio"
MANIFEST = AUDIO_DIR / "spoken.json"

RATE = 16_000
# Whisper clips a first syllable that starts at sample zero, and the server's
# VAD needs to hear the utterance stop; the padding is for both, not for looks.
LEAD_SILENCE_SECONDS = 0.5
TRAIL_SILENCE_SECONDS = 0.8

# filename -> (voice, exactly what the voice is told to say)
FIXTURES: dict[str, tuple[str, str]] = {
    "dia-largo.wav": (
        "Mónica",
        "Hoy tuve un día muy largo y me gustaría hablar de ello contigo.",
    ),
    "hola-alder.wav": ("Mónica", "Hola Alder, buenas tardes."),
    "como-estas.wav": ("Mónica", "¿Cómo estás esta mañana?"),
}


def _synthesise(voice: str, text: str, destination: Path) -> None:
    """Speak one sentence into a 16 kHz mono 16-bit WAV, padded at both ends."""
    with tempfile.TemporaryDirectory() as scratch:
        spoken = Path(scratch) / "spoken.aiff"
        converted = Path(scratch) / "converted.wav"
        subprocess.run(
            ["say", "-v", voice, "-o", str(spoken), text],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            [
                "afconvert",
                str(spoken),
                str(converted),
                "-f",
                "WAVE",
                "-d",
                f"LEI16@{RATE}",
                "-c",
                "1",
            ],
            check=True,
            capture_output=True,
        )
        with wave.open(str(converted), "rb") as source:
            assert source.getframerate() == RATE, source.getframerate()
            assert source.getnchannels() == 1, source.getnchannels()
            assert source.getsampwidth() == 2, source.getsampwidth()
            frames = source.readframes(source.getnframes())

    lead = b"\x00\x00" * round(LEAD_SILENCE_SECONDS * RATE)
    trail = b"\x00\x00" * round(TRAIL_SILENCE_SECONDS * RATE)
    with wave.open(str(destination), "wb") as sink:
        sink.setnchannels(1)
        sink.setsampwidth(2)
        sink.setframerate(RATE)
        sink.writeframes(lead + frames + trail)


def main() -> int:
    # `platform.system()` rather than `sys.platform`: the latter is a literal to
    # a type checker, which then reads this whole guard as dead code.
    if platform.system() != "Darwin":
        print("macOS only: `say` and `afconvert` are the synthesiser.", file=sys.stderr)
        return 1

    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, dict[str, str]] = {}
    for filename, (voice, text) in sorted(FIXTURES.items()):
        destination = AUDIO_DIR / filename
        _synthesise(voice, text, destination)
        manifest[filename] = {"voice": voice, "text": text}
        print(f"{filename}: {destination.stat().st_size} bytes — {text!r}")

    MANIFEST.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {MANIFEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
