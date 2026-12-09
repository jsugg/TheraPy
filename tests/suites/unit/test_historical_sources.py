"""The vendored historical sources are the pinned commits' exact bytes."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

import tests.utils.historical_source as historical
from tests.utils.historical_source import (
    MANIFEST,
    ROOT,
    git_blob_id,
    historical_source,
    vendored_path,
)

SPECS = sorted(json.loads(MANIFEST.read_text(encoding="utf-8")))


@pytest.mark.parametrize("spec", SPECS)
def test_each_vendored_file_has_its_recorded_blob_id(spec: str) -> None:
    expected = json.loads(MANIFEST.read_text(encoding="utf-8"))[spec]
    assert git_blob_id(vendored_path(spec).read_bytes()) == expected
    assert historical_source(spec) == vendored_path(spec).read_bytes()


@pytest.mark.parametrize("spec", SPECS)
def test_a_clone_with_the_history_agrees_with_the_vendored_blob(spec: str) -> None:
    resolved = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", spec],
        cwd=ROOT.parents[2],
        capture_output=True,
        text=True,
    )
    expected = json.loads(MANIFEST.read_text(encoding="utf-8"))[spec]
    assert resolved.returncode != 0 or resolved.stdout.strip() == expected


def test_every_vendored_file_is_in_the_manifest() -> None:
    on_disk = {
        f"{path.relative_to(ROOT).parts[0]}:{'/'.join(path.relative_to(ROOT).parts[1:]).removesuffix('.blob')}"
        for path in ROOT.rglob("*.blob")
    }
    assert on_disk == set(SPECS)


def test_a_corrupted_copy_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = SPECS[0]
    copy = tmp_path / vendored_path(spec).relative_to(ROOT)
    copy.parent.mkdir(parents=True)
    copy.write_bytes(vendored_path(spec).read_bytes() + b"\n")
    (tmp_path / MANIFEST.name).write_bytes(MANIFEST.read_bytes())
    monkeypatch.setattr(historical, "ROOT", tmp_path)
    monkeypatch.setattr(historical, "MANIFEST", tmp_path / MANIFEST.name)
    with pytest.raises(ValueError, match="does not match its recorded blob"):
        historical.historical_source(spec)
