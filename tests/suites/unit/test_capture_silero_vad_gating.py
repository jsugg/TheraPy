from pathlib import Path

import pytest

from tests.utils.node_contract import check_node_tests

pytestmark = pytest.mark.unit


def test_capture_silero_vad_gating() -> None:
    runner = Path(__file__).with_name("capture_silero_vad_gating.mjs")
    check_node_tests(
        runner, 58, timeout=300, cwd=runner.parents[3],
        required=tuple(
            f"16 kHz: {name} opens at its first voiced frame and the turn is the input, byte for byte"
            for name in ("one_sentence_16k.wav", "dia-largo.wav", "hola-alder.wav")
        ),
    )
