"""The browser's Silero VAD scores every frame as faster_whisper does on the server."""

from __future__ import annotations

import json
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest
from faster_whisper.utils import get_assets_path
from faster_whisper.vad import SileroVADModel
from numpy.typing import NDArray

pytestmark = pytest.mark.unit

RATE = 16000
FRAME = 512
REPO = Path(__file__).parents[3]
VENDORED = REPO / "src/therapy/server/static/vendor/vad/silero_vad_v6.onnx"
AUDIO = REPO / "tests/data/audio"


def read_pcm(name: str) -> NDArray[np.float32]:
    with wave.open(str(AUDIO / name)) as clip:
        assert (clip.getframerate(), clip.getnchannels(), clip.getsampwidth()) == (
            RATE,
            1,
            2,
        )
        pcm = np.frombuffer(clip.readframes(clip.getnframes()), np.int16)
    return pcm.astype(np.float32) / np.float32(32768)


def _noise() -> dict[str, NDArray[np.float64]]:
    rng = np.random.default_rng(7)
    t = np.arange(2 * RATE) / RATE
    claps = np.zeros(2 * RATE)
    for k in range(6):
        start, n = 1000 + int(0.3 * RATE * k), int(0.02 * RATE)
        claps[start : start + n] += (
            rng.standard_normal(n) * np.exp(-np.arange(n) / 60) * 0.8
        )
    clicks = np.zeros(2 * RATE)
    for k in range(5):
        start = 800 + int(0.4 * RATE * k)
        clicks[start : start + 800] = 0.2 * np.sin(
            2 * np.pi * 1000 * np.arange(800) / RATE
        )
    return {
        "white": rng.standard_normal(3 * RATE) * 0.1,
        "claps": claps,
        "thump": 0.5 * np.sin(2 * np.pi * 40 * t[: int(0.4 * RATE)]),
        "clicks": clicks,
    }


def whisper_probabilities(
    model: SileroVADModel, audio: NDArray[np.float32]
) -> NDArray[np.float32]:
    # SileroVADModel zeroes its input's last 64 samples in place; a spare frame takes that.
    padded = np.concatenate([audio, np.zeros(-len(audio) % FRAME + FRAME)]).astype(
        np.float32
    )
    return model(padded).ravel()[:-1]


def test_the_shipped_model_is_faster_whisper_s() -> None:
    assert (
        VENDORED.read_bytes()
        == (Path(get_assets_path()) / "silero_vad_v6.onnx").read_bytes()
    )


def test_browser_probabilities_match_faster_whisper(tmp_path: Path) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("requires the host Node runtime")
    clips = {
        name: read_pcm(name)
        for name in ("one_sentence_16k.wav", "dia-largo.wav", "hola-alder.wav")
    } | _noise()
    model = SileroVADModel(str(VENDORED))
    paths: list[str] = []
    expected: list[NDArray[np.float32]] = []
    for name, audio in clips.items():
        whole = np.concatenate([audio, np.zeros(-len(audio) % FRAME)]).astype(
            np.float32
        )
        path = tmp_path / f"{name}.f32"
        path.write_bytes(whole.tobytes())
        paths.append(str(path))
        expected.append(whisper_probabilities(model, whole))
    result = subprocess.run(
        [
            node,
            str(Path(__file__).with_name("silero_vad_parity.mjs")),
            str(VENDORED),
            *paths,
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    measured = json.loads(result.stdout)
    for name, want, got in zip(clips, expected, measured["probs"], strict=True):
        got = np.array(got)
        assert got.shape == want.shape, name
        worst = int(np.argmax(np.abs(got - want)))
        assert abs(got[worst] - want[worst]) < 1e-4, (
            name,
            worst,
            got[worst],
            want[worst],
        )
    speech = np.concatenate(expected[:3])
    assert (speech >= 0.55).sum() > 150, "the parity clips must contain speech"
    assert max(p.max() for p in expected[3:]) < 0.55, (
        "the parity noise must not be speech"
    )
