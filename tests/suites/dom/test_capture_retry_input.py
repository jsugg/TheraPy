"""Recovery retry must keep delivered PCM and require the send proof (R74 7/8)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import Page

pytestmark = pytest.mark.dom
_FOLDER = Path(__file__).parent
# The retained span of the absent-bus hold: its earliest press frame through its release tail.
_RETAINED = (6144, 17664)
# Twenty callbacks with no input bus, 600 to 760 ms.
_ABSENT = (9600, 12160)
# Amendment 4: the proved checkpoint opens at the earliest frame of its [1920, 2048] press
# mapping and ends with the last block delivered before the checkpoint.
_PROVED_SAFE = {"first": 1920, "end": 2944}


def _tag(frame: int) -> int:
    return 0 if frame % 97 == 0 else -(frame + 1)


@pytest.fixture(scope="module")
def retry_inputs() -> dict[str, dict[str, Any]]:
    result = subprocess.run(
        ["nice", "-n", "10", "node", str(_FOLDER / "capture_retry_input_cases.mjs")],
        cwd=_FOLDER.parents[2], capture_output=True, text=True, check=True,
    )
    return {row["name"]: row for row in json.loads(result.stdout)}


def test_retry_after_reopen_contains_only_delivered_middle_bus_samples(static_page: Page, retry_inputs: dict[str, dict[str, Any]]):
    row = retry_inputs["absent-middle-bus"]
    result = static_page.evaluate(_REOPEN, row["effects"])
    evidence = {key: value for key, value in result.items() if key != "pcm"}
    print("RETRY_MIDDLE_BUS", evidence, flush=True)
    expected = [_tag(frame) for frame in range(*_RETAINED) if not _ABSENT[0] <= frame < _ABSENT[1]]
    assert row["missingCallbacks"] == 20
    assert row["expected"] == expected, "the fixture's delivered bus is not the tagged input"
    assert result["durable"], evidence
    assert result["offered"], evidence
    assert len(result["pcm"]) == len(expected), evidence
    mismatch = next((i for i, (got, want) in enumerate(zip(result["pcm"], expected, strict=True)) if got != want), None)
    assert mismatch is None, (
        "retry after reopen is not the delivered samples in order",
        {**evidence, "offset": mismatch, "got": result["pcm"][mismatch], "want": expected[mismatch]},
    )


@pytest.mark.parametrize("case", ["wide", "pending", "failed", "proved"])
def test_checkpoint_retry_after_reopen_requires_the_send_proof(static_page: Page, retry_inputs: dict[str, dict[str, Any]], case: str):
    row = retry_inputs[case]
    assert row["effects"], row
    result = static_page.evaluate(_REOPEN, row["effects"])
    evidence = {key: value for key, value in result.items() if key != "pcm"}
    print("RETRY_CHECKPOINT", case, evidence, flush=True)
    assert result["durable"], evidence
    assert result["offered"] is row["expectedRetry"], (
        "unproved checkpoint was offered for retry after reopen", case, evidence,
    )
    assert result["canSend"] is row["expectedRetry"], evidence
    if row["expectedRetry"]:
        first, end = _PROVED_SAFE["first"], _PROVED_SAFE["end"]
        assert result["pcm"] == list(range(first + 1, end + 1)), evidence
        assert row["effects"][0]["safe"] == _PROVED_SAFE, row["effects"][0]["safe"]


_REOPEN = r"""async effects=>{
  const {RecoveryStore,openRecoveryDatabase}=await import('/capture-v62/recovery-store.js');
  const name=crypto.randomUUID(),open=()=>openRecoveryDatabase(name);
  const store=new RecoveryStore({open});await store.ready;
  let reopened;
  try{
    for(const effect of effects){
      effect.createdAt=Date.now();
      if(effect.raw){
        effect.raw.pcm=Int16Array.from(effect.raw.pcm);
        if(!await store.checkpoint(effect))throw Error('checkpoint was not persisted');
      }else{effect.pcm=Int16Array.from(effect.pcm);store.retain(effect);await store.flush();}
    }
    store.close();reopened=new RecoveryStore({open});await reopened.ready;
    const entries=reopened.items();
    if(entries.length!==1)throw Error(`expected one recovered hold, got ${entries.length}`);
    const entry=entries[0],intent=await reopened.prepareRetry(entry.record.id);
    return {durable:entry.durable,type:entry.record.effect.type,canSend:entry.record.effect.canSend??null,
      offered:!!intent,frames:intent?.pcm.length??0,zeros:intent?.pcm.filter(x=>x===0).length??0,
      pcm:Array.from(intent?.pcm??[])};
  }finally{store.close();reopened?.close();indexedDB.deleteDatabase(name);}
}"""
