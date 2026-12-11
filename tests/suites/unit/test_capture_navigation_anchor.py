"""Offline check that the native-reader capture-core anchor uniquely targets readSource."""
from pathlib import Path

import pytest

from tests.suites.dom.capture_input_observer import (
    NATIVE_READER_COPY_TO_ANCHOR,
    instrument_native_capture_core,
)

pytestmark = pytest.mark.unit

_CAPTURE_CORE = (
    Path(__file__).parents[3] / "src/therapy/server/static/capture-v62/capture-core.js"
)


def test_native_reader_copy_to_anchor_matches_only_read_source() -> None:
    core = _CAPTURE_CORE.read_text()

    assert core.count(NATIVE_READER_COPY_TO_ANCHOR) == 1

    read_source_start = core.index("async function readSource(")
    relay_source_start = core.index("async function relaySource(")
    anchor_pos = core.index(NATIVE_READER_COPY_TO_ANCHOR)

    assert read_source_start < anchor_pos < relay_source_start

    instrumented = instrument_native_capture_core(core)
    assert instrumented.count("type:'fixture-native-input'") == 1

    instrumented_relay_start = instrumented.index("async function relaySource(")
    injection_pos = instrumented.index("type:'fixture-native-input'")
    assert read_source_start < injection_pos < instrumented_relay_start
    assert instrumented[instrumented_relay_start:] == core[relay_source_start:]
