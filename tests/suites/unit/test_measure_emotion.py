"""The offline tool uses synthetic audio and the app's subprocess adapter."""

import csv
import os
import subprocess
import sys
import wave
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import cast

import pytest


def test_measurement_outputs_results_and_no_database(tmp_path: Path) -> None:
    folder = tmp_path / "audio"
    folder.mkdir()
    with wave.open(str(folder / "tone.wav"), "wb") as wav:
        wav.setparams((1, 2, 16000, 16000, "NONE", "not compressed"))
        wav.writeframes(b"\x00\x10" * 16000)
    expected = tmp_path / "expected.csv"
    expected.write_text("file,label\ntone.wav,calm\n")
    target = tmp_path / "results.csv"
    root = Path(__file__).resolve().parents[3]
    result = subprocess.run(
        [
            sys.executable,
            str(root / "tests/scripts/measure_emotion.py"),
            str(folder),
            "--model",
            str(tmp_path / "synthetic-model"),
            "--language",
            "en",
            "--python",
            sys.executable,
            "--expected",
            str(expected),
            "--output",
            str(target),
            "--cache",
            str(tmp_path / "cache"),
        ],
        env={
            **os.environ,
            "PYTHONPATH": str(root / "tests/fixtures/fake_ser")
            + os.pathsep
            + str(root / "src"),
        },
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    rows = list(csv.DictReader(target.open()))
    assert len(rows) == 1
    assert rows[0]["file"] == "tone.wav"
    assert rows[0]["language"] == "en"
    assert rows[0]["outcome"] == "reading"
    assert float(rows[0]["duration_s"]) == 1
    assert float(rows[0]["confidence"]) >= 0.9
    summary = target.with_suffix(".txt").read_text()
    assert "p50" in summary
    assert "p95" in summary
    assert "First call" in summary
    assert "calm" in summary
    assert "Peak memory" in summary
    assert not list(tmp_path.rglob("*.db"))
    assert not list(tmp_path.rglob("*.sqlite*"))


def _tool() -> dict[str, object]:
    import runpy

    return runpy.run_path(
        str(Path(__file__).resolve().parents[2] / "scripts/measure_emotion.py")
    )


def _wav(path: Path, *, rate: int = 16000, channels: int = 1) -> None:
    with wave.open(str(path), "wb") as audio:
        audio.setparams((channels, 2, rate, rate, "NONE", "not compressed"))
        audio.writeframes(b"\x00\x10" * rate * channels)


def _measure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    names: Mapping[str, bytes | None],
    *,
    manifest: str | None = None,
    ticks: Sequence[float] | None = None,
) -> tuple[list[dict[str, str]], str, list[tuple[str, int, int]], list[str]]:
    import argparse

    from tests.utils.fake_ser import ser_record

    tool = _tool()
    measure = cast(Callable[[argparse.Namespace], int], tool["measure"])
    measure_globals = cast(dict[str, object], measure.__globals__)
    if ticks is not None:
        from types import SimpleNamespace

        clock = iter(ticks)
        monkeypatch.setitem(
            measure_globals,
            "time",
            SimpleNamespace(monotonic=lambda: next(clock)),
        )
    calls: list[tuple[str, int, int]] = []
    languages: list[str] = []

    class Analyser:
        def __init__(self, language: str) -> None:
            self.language = language

        def warm_up(self) -> None:
            pass

        def analyze(self, pcm: bytes, rate: int) -> dict[str, object]:
            calls.append((self.language, len(pcm), rate))
            return ser_record("ok" if self.language == "en" else "language_unproven")

        def close(self) -> None:
            pass

    def factory(env: Mapping[str, str]) -> Analyser:
        languages.append(env["THERAPY_SER_LANGUAGE"])
        return Analyser(env["THERAPY_SER_LANGUAGE"])

    monkeypatch.setitem(
        measure_globals, "analyser_from_environment", factory
    )
    folder = tmp_path / "clips"
    folder.mkdir(exist_ok=True)
    for name, value in names.items():
        if value is None:
            _wav(folder / name)
        else:
            (folder / name).write_bytes(value)
    metadata = tmp_path / "languages.csv"
    if manifest is not None:
        metadata.write_text(manifest)
    target = tmp_path / "output.csv"
    args = argparse.Namespace(
        folder=folder,
        model=tmp_path / "fixture.model",
        language="en",
        python=sys.executable,
        expected=metadata if manifest else None,
        output=target,
        threads=2,
        cache=tmp_path / "cache",
    )
    assert measure(args) == 0
    return (
        list(csv.DictReader(target.open())),
        target.with_suffix(".txt").read_text(),
        calls,
        languages,
    )


def test_zero_byte_header_truncation_and_invalid_wav_are_visible_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows, summary, calls, _ = _measure(
        tmp_path,
        monkeypatch,
        {
            "a-valid.wav": None,
            "empty.wav": b"",
            "header.wav": b"RIFF",
            "invalid.wav": b"not a wave",
        },
    )
    assert {row["file"]: row["outcome"] for row in rows} == {
        "a-valid.wav": "reading",
        "empty.wav": "unreadable",
        "header.wav": "unreadable",
        "invalid.wav": "unreadable",
    }
    assert len(calls) == 1
    assert "Analysed: 1" in summary
    assert "Refused: 3" in summary
    assert "unreadable: 3" in summary
    assert "Warm processing seconds: p50 n/a, p95 n/a" in summary


def test_short_wav_payload_is_unreadable_and_does_not_reach_analyser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "clips"
    folder.mkdir()
    _wav(folder / "truncated.wav")
    payload = (folder / "truncated.wav").read_bytes()[:-2]
    rows, summary, calls, _ = _measure(
        tmp_path, monkeypatch, {"truncated.wav": payload}
    )
    assert rows[0]["outcome"] == "unreadable"
    assert calls == []
    assert "Analysed: 0" in summary


def test_decode_failure_is_not_a_warm_sample_and_first_actual_call_is_separate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows, summary, calls, _ = _measure(
        tmp_path,
        monkeypatch,
        {
            "a-invalid.wav": b"not a wave",
            "b-valid.wav": None,
            "c-invalid.wav": b"no wave either",
        },
    )
    assert len(calls) == 1
    assert rows[0]["processing_s"] == ""
    assert rows[0]["first_call_s"] == ""
    assert float(rows[1]["first_call_s"]) >= float(rows[1]["processing_s"])
    assert "Warm processing seconds: p50 n/a, p95 n/a" in summary


def test_language_column_overrides_default_for_each_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows, summary, calls, languages = _measure(
        tmp_path,
        monkeypatch,
        {
            "english.wav": None,
            "spanish.wav": None,
            "portuguese.wav": None,
        },
        manifest="file,language,label\nenglish.wav,,calm\nspanish.wav,es,calm\nportuguese.wav,pt,calm\n",
    )
    assert {
        row["file"]: (row["language"], row["outcome"], row["label"]) for row in rows
    } == {
        "english.wav": ("en", "reading", "sad"),
        "spanish.wav": ("es", "language_unproven", ""),
        "portuguese.wav": ("pt", "language_unproven", ""),
    }
    assert set(languages) == {"en", "es", "pt"}
    assert {call[0] for call in calls} == {"en", "es", "pt"}
    assert "language_unproven: 2" in summary


def test_stereo_and_native_sample_rates_are_declared_and_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "clips"
    folder.mkdir()
    _wav(folder / "stereo44.wav", rate=44100, channels=2)
    _wav(folder / "mono48.wav", rate=48000)
    rows, summary, calls, _ = _measure(tmp_path, monkeypatch, {})
    assert {
        (int(row["input_sample_rate_hz"]), int(row["channels"])) for row in rows
    } == {(44100, 2), (48000, 1)}
    assert {(call[1], call[2]) for call in calls} == {
        (44100 * 2, 44100),
        (48000 * 2, 48000),
    }
    assert "stereo" in summary.lower()
    assert "44100" in summary
    assert "48000" in summary
    assert "SER resamples to 16000 Hz" in summary


def test_webm_m4a_and_unknown_inputs_remain_visible_when_decoder_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    def missing_decoder(name: str) -> None:
        return None

    monkeypatch.setattr(shutil, "which", missing_decoder)
    rows, summary, calls, _ = _measure(
        tmp_path,
        monkeypatch,
        {"a.webm": b"clip", "b.m4a": b"clip", "c.unknown": b"clip"},
    )
    assert len(rows) == 3
    assert all(row["outcome"] == "unsupported_format" for row in rows)
    assert all(row["reason"] for row in rows)
    assert calls == []
    assert "FFmpeg unavailable" in summary
    assert "unsupported_format: 3" in summary


def test_warm_percentiles_use_only_the_second_adapter_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows, summary, calls, _ = _measure(
        tmp_path,
        monkeypatch,
        {
            "a.wav": None,
            "b-invalid.wav": b"invalid",
            "c.wav": None,
        },
        ticks=[0, 1, 1, 3, 10, 14],
    )
    assert len(calls) == 2
    assert float(rows[0]["first_call_s"]) == 3
    assert rows[1]["processing_s"] == ""
    assert float(rows[2]["processing_s"]) == 4
    assert "Warm analyser calls: 1" in summary
    assert "Warm processing seconds: p50 4.000000, p95 4.000000" in summary
    assert "Warm processing / audio length: p50 4.000000, p95 4.000000" in summary


@pytest.mark.parametrize(
    ("extension", "codec", "rate"), [("webm", "libopus", 48000), ("m4a", "aac", 44100)]
)
def test_browser_and_phone_formats_are_decoded_at_their_native_rate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extension: str,
    codec: str,
    rate: int,
) -> None:
    import shutil

    assert shutil.which("ffmpeg")
    folder = tmp_path / "clips"
    folder.mkdir()
    source = tmp_path / "synthetic.wav"
    _wav(source, rate=rate, channels=2)
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(source),
            "-threads",
            "1",
            "-c:a",
            codec,
            str(folder / ("clip." + extension)),
        ],
        check=True,
        timeout=20,
    )
    rows, summary, calls, _ = _measure(tmp_path, monkeypatch, {})
    assert rows[0]["outcome"] == "reading"
    assert int(rows[0]["input_sample_rate_hz"]) == rate
    assert int(rows[0]["channels"]) == 2
    assert len(calls) == 1
    assert calls[0][2] == rate
    assert float(rows[0]["duration_s"]) == cast(Callable[..., object], vars(pytest)["approx"])(1, abs=0.05)
    assert "FFmpeg available" in summary


def test_missing_manifest_cells_use_the_default_language(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows, _, calls, _ = _measure(
        tmp_path,
        monkeypatch,
        {"english.wav": None},
        manifest="file,language,label\nenglish.wav\n",
    )
    assert rows[0]["language"] == "en"
    assert rows[0]["outcome"] == "reading"
    assert len(calls) == 1
