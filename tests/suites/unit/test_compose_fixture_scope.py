import ast
import os
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import BinaryIO, cast

import pytest

from tests.scripts import compose_test_env, e2e_process_state
from tests.scripts import run_e2e_shards as shards

KEY = "THERAPY_TURN_PASSWORD"
FIXTURE = "therapy-test-fixture"


@pytest.fixture
def no_project_credential(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    for key in (*os.environ, KEY):
        if key.startswith("COMPOSE_") or key == KEY:
            monkeypatch.delenv(key, raising=False)


def test_shard_entrypoint_never_exposes_the_fixture_to_lifecycle(
    no_project_credential: None, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = Path(shards.__file__)
    main_guard = ast.parse(source.read_text(), filename=str(source)).body[-1]
    calls: list[list[str]] = []

    def run(command: list[str], **options: object) -> subprocess.CompletedProcess[str]:
        environment = options.get("env", os.environ)
        assert isinstance(environment, Mapping)
        configured = cast("Mapping[object, object]", environment).get(KEY)
        assert configured is None
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="")

    def main() -> None:
        assert shards._converge_gate_runtime() == 0  # pyright: ignore[reportPrivateUsage]
        assert shards.restore_shipped_runtime() == 0
        assert shards._recreate_relay() == 0  # pyright: ignore[reportPrivateUsage]

    monkeypatch.setattr(shards.subprocess, "run", run)
    with pytest.raises(SystemExit):
        exec(
            compile(ast.Module(body=[main_guard], type_ignores=[]), str(source), "exec"),
            {
                "__name__": "__main__", "__package__": "tests.scripts", "main": main,
                "os": os, "compose_test_env": compose_test_env,
            },
        )
    assert sum("up" in command for command in calls) == 3
    assert KEY not in os.environ


def test_shard_passes_the_fixture_only_to_its_pytest_child(
    no_project_credential: None, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def child(
        _command: Sequence[str], environment: Mapping[str, str], _state: Path, *,
        stdout: BinaryIO | None, stderr: BinaryIO | None,
    ) -> int:
        assert environment[KEY] == FIXTURE
        assert KEY not in os.environ
        return 37

    monkeypatch.setattr(shards, "_run_owned_pytest", child)
    assert shards._run_pytest_process(["pytest"]) == 37  # pyright: ignore[reportPrivateUsage]


def test_reap_marker_uses_the_fixture_only_for_compose_exec(
    no_project_credential: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def run(command: list[str], **options: object) -> subprocess.CompletedProcess[bytes]:
        assert command[:3] == ["docker", "compose", "exec"]
        assert options["cwd"] == tmp_path
        environment = options.get("env", os.environ)
        assert isinstance(environment, Mapping)
        configured = cast("Mapping[object, object]", environment).get(KEY)
        assert configured == FIXTURE
        assert KEY not in os.environ
        return subprocess.CompletedProcess(command, 0, stdout=b"")

    def stage_helper(_path: Path) -> str:
        return "reaper.py"

    monkeypatch.setattr(e2e_process_state, "_REPO", tmp_path)
    monkeypatch.setattr(e2e_process_state, "stage_helper", stage_helper)
    monkeypatch.setattr(e2e_process_state.subprocess, "run", run)
    assert e2e_process_state.reap_marker("marker").gone
    assert KEY not in os.environ
