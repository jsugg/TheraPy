"""Offline checks for the AC-3 mutation against the certified source blob."""

from __future__ import annotations

import ast
import asyncio
import json
import subprocess
from collections.abc import Callable, Coroutine
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from tests.scripts import apply_mutation as tool
from tests.suites.e2e.transcript_identity import transcripts_identify

pytestmark = pytest.mark.unit

_BASE = "94b984d408316386da7024191d6f0bb344a78216"
_KEY = "AC-3"
_SOURCE = "src/therapy/integrations/pipecat/pipeline.py"
_SPOKEN = ("Cómo estás hoy", "Ha sido un día largo")
_ORDER_FAILURE = "the first utterance was not the first user message"
_SECOND_ORDER_FAILURE = (
    "the second utterance did not arrive after the first user message"
)


def _run(repo: Path, command: str, *args: str) -> int:
    return tool.main(
        ["--repo", str(repo), "--state-dir", str(repo / "state"), command, _KEY, *args]
    )


async def _claimed_publications(
    source: bytes,
) -> tuple[list[str], list[str], list[int | None]]:
    # Execute the candidate method with in-memory persistence and a frame sink.
    assembler = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.ClassDef) and node.name == "UserTurnAssembler"
    )
    method = next(
        node
        for node in assembler.body
        if isinstance(node, ast.AsyncFunctionDef)
        and node.name == "_persist_and_confirm"
    )
    stored: list[str] = []
    sent: list[str] = []

    def persist(
        _audio: bytes, words: str, language: str, _turn: str, _claim: str
    ) -> SimpleNamespace:
        stored.append(words)
        return SimpleNamespace(
            id=len(stored), session_id="session", text=words, language=language
        )

    async def push(frame: SimpleNamespace) -> None:
        message = cast(dict[str, object], frame.message)
        assert message["has_audio"] is True
        assert message["session_id"] == "session"
        sent.append(cast(str, message["text"]))

    async def run_inline(
        _lane: object, call: Callable[..., object], *args: object
    ) -> object:
        return call(*args)

    def count(_kind: str, _result: str) -> None:
        pass

    namespace: dict[str, object] = {
        "asyncio": asyncio,
        "PersistedVoiceTurn": SimpleNamespace,
        "OutputTransportMessageUrgentFrame": SimpleNamespace,
        "WorkloadClass": SimpleNamespace(REALTIME="realtime"),
        "run_in_thread": run_inline,
        "replace": replace,
        "_count_data_channel": count,
    }
    exec(
        compile(ast.Module(body=[method], type_ignores=[]), _SOURCE, "exec"), namespace
    )
    publish = cast(
        Callable[
            [SimpleNamespace, bytes, str, str, str, str, dict[str, object]],
            Coroutine[object, object, SimpleNamespace | None],
        ],
        namespace[method.name],
    )
    instance = SimpleNamespace(
        _persist_client_turn=persist, _on_persisted=None, push_frame=push
    )
    returned: list[int | None] = []
    for index, words in enumerate(_SPOKEN):
        turn_id = f"turn-{index}"
        result = await publish(
            instance,
            b"pcm",
            words,
            "es",
            turn_id,
            f"claim-{index}",
            {"role": "user", "type": "transcript", "turn_id": turn_id},
        )
        returned.append(None if result is None else cast(int, result.id))
        # Let a detached write finish before the next claim, as in the server log.
        await asyncio.sleep(0)
        assert stored == list(_SPOKEN[: index + 1])
    return sent, stored, returned


def test_ac3_applied_mutation_reverses_claimed_publications(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[2]
    original = subprocess.check_output(["git", "show", f"{_BASE}:{_SOURCE}"], cwd=repo)
    target = tmp_path / _SOURCE
    target.parent.mkdir(parents=True)
    target.write_bytes(original)
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", _SOURCE], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-qm", "fixture"], cwd=tmp_path, check=True)

    assert asyncio.run(_claimed_publications(original)) == (
        list(_SPOKEN),
        list(_SPOKEN),
        [1, 2],
    )
    assert _run(tmp_path, "apply") == 0
    try:
        assert _run(tmp_path, "verify") == 0
        mutated = target.read_bytes()
        assert mutated != original
        sent, stored, returned = asyncio.run(_claimed_publications(mutated))
        assert sent == list(reversed(_SPOKEN))
        assert stored == list(_SPOKEN)
        assert returned == [1, 2]
    finally:
        assert _run(tmp_path, "restore") == 0
        assert target.read_bytes() == original


@pytest.mark.parametrize(
    ("wire", "failure", "expected"),
    [
        (_SPOKEN[::-1], _ORDER_FAILURE, 0),
        (_SPOKEN, _ORDER_FAILURE, 5),
        (_SPOKEN[:1], _ORDER_FAILURE, 5),
        (_SPOKEN[::-1], "unrelated failure", 5),
        ((_SPOKEN[0], _SPOKEN[0]), _SECOND_ORDER_FAILURE, 5),
        ((_SPOKEN[1], _SPOKEN[1]), _ORDER_FAILURE, 5),
    ],
    ids=[
        "swapped",
        "in-order",
        "missing",
        "wrong-reason",
        "duplicate-a",
        "duplicate-b",
    ],
)
def test_ac3_red_check_requires_order_failure_with_both_transcripts(
    tmp_path: Path, wire: tuple[str, ...], failure: str, expected: int
) -> None:
    wire_passed = transcripts_identify(wire, _SPOKEN)
    marker = {
        "ac": _KEY,
        "evaluated": True,
        "passed": wire_passed,
        "expected_count": 2,
        "expected_texts": _SPOKEN,
        "wire": {"count": len(wire), "passed": wire_passed, "texts": wire},
        "visible": {"count": 2, "passed": True, "texts": _SPOKEN},
        "durable": {"count": 2, "passed": True, "texts": _SPOKEN},
    }
    log = tmp_path / "carrier.log"
    log.write_text(
        f"GATE_ASSERTION {json.dumps(marker)}\nAssertionError: {failure}\n"
        f"FAILED {tool.BY_KEY[_KEY].carrier} - AssertionError: {failure}\n",
        encoding="utf-8",
    )
    assert _run(tmp_path, "red-check", str(log)) == expected
