import json
import subprocess
from typing import cast

import pytest

from tests.scripts import preflight_quiet_host as preflight
from therapy import llm_defaults


def test_preflight_probes_the_shared_ollama_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = "replacement-preflight"
    base_url = "http://replacement.invalid:11434/v1"
    monkeypatch.setattr(llm_defaults, "OLLAMA_MODEL", model)
    monkeypatch.setattr(llm_defaults, "OLLAMA_BASE_URL", base_url)
    requests: list[tuple[str, object]] = []

    def curl(args: list[str]) -> subprocess.CompletedProcess[str]:
        assert args[0] == "curl"
        url = args[args.index("POST") + 1]
        payload = cast("dict[str, object]", json.loads(args[args.index("-d") + 1]))
        requests.append((url, payload["model"]))
        return subprocess.CompletedProcess(args, 0, stdout='{"choices": []}')

    monkeypatch.setattr(preflight, "_run", curl)
    result = preflight._probe_ollama()  # pyright: ignore[reportPrivateUsage]

    assert result.ok
    assert requests == [(f"{base_url}/chat/completions", model)]
