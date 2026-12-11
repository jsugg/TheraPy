import json
import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import httpx
import pytest

from scripts.observability import experiment
from scripts.observability.evaluate_behavior import BehaviorCase
from therapy import llm_defaults

_MODEL = "replacement-judge"
_BASE_URL = "http://replacement.invalid:11434/v1"
_JUDGE_REPLY = '{"verdict":"pass","rationale_category":"meets_expectations"}'


def test_ollama_judge_cli_uses_shared_defaults(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("THERAPY_LLM_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.setattr(llm_defaults, "OLLAMA_MODEL", _MODEL)
    monkeypatch.setattr(llm_defaults, "OLLAMA_BASE_URL", _BASE_URL)

    case = BehaviorCase(
        id="tone",
        dimension="helpfulness_tone",
        user_input="Today was difficult.",
        expected_behavior=["acknowledge the difficulty"],
        forbidden_behavior=["dismiss the difficulty"],
        high_risk=False,
    )
    monkeypatch.setattr(experiment, "load_behavior_cases", lambda: [case])
    responses = tmp_path / "responses.json"
    responses.write_text(json.dumps({"tone": "That sounds difficult."}))

    requests: list[tuple[str, object]] = []
    manifests: list[Mapping[str, object]] = []

    def post(url: str, *, json: dict[str, object], timeout: float) -> httpx.Response:
        requests.append((url, json["model"]))
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={"choices": [{"message": {"content": _JUDGE_REPLY}}]},
        )

    def write_manifest(manifest: Mapping[str, object], output: Path) -> str:
        manifests.append(manifest)
        return str(output)

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(experiment, "write_experiment_manifest", write_manifest)
    assert (
        experiment.main(
            [
                "--responses",
                str(responses),
                "--judge",
                "ollama",
                "--samples",
                "1",
                "--output",
                str(tmp_path / "manifest.json"),
            ]
        )
        == 0
    )

    (manifest,) = manifests
    config = cast("dict[str, object]", manifest["judge_config"])
    assert (requests, config.get("model")) == (
        [(f"{_BASE_URL}/chat/completions", _MODEL)],
        _MODEL,
    )


def test_experiment_manifest_resolves_omitted_model_at_call_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("THERAPY_LLM_MODEL", "cli-only-model")
    monkeypatch.setattr(llm_defaults, "OLLAMA_MODEL", _MODEL)

    def completion(prompt: str, *, temperature: float) -> str:
        pytest.fail("An empty case list should not invoke the judge")

    manifest = experiment.build_experiment_manifest(
        [], {}, judge="ollama", completion=completion
    )
    config = cast("dict[str, object]", manifest["judge_config"])
    assert config["model"] == _MODEL


def test_direct_experiment_uses_its_own_checkout(
    monkeypatch: pytest.MonkeyPatch, repo_root: Path, tmp_path: Path
) -> None:
    checkout = tmp_path / "checkout"
    for name in (
        "pyproject.toml",
        "src/therapy/__init__.py",
        "src/therapy/llm_defaults.py",
        "tests/data/observability/behavior/cases.json",
    ):
        target = checkout / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repo_root / name, target)
    shutil.copytree(
        repo_root / "scripts/observability",
        checkout / "scripts/observability",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    foreign = tmp_path / "foreign"
    (foreign / "therapy").mkdir(parents=True)
    (foreign / "therapy/__init__.py").touch()
    monkeypatch.setenv("PYTHONPATH", str(foreign))

    responses = checkout / "responses.json"
    responses.write_text(
        json.dumps(
            {
                case["id"]: "That sounds difficult."
                for case in experiment.load_behavior_cases()
            }
        )
    )
    output = checkout / ".local" / "manifest.json"
    result = subprocess.run(
        [
            sys.executable,
            str(checkout / "scripts/observability/experiment.py"),
            "--responses",
            str(responses),
            "--output",
            str(output),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    manifest = cast("dict[str, object]", json.loads(output.read_text()))
    assert manifest["report_type"] == "therapy-behavior-experiment"
    assert manifest["judge_config"] == "none"
