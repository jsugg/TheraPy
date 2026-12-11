import math

import pytest
from playwright.sync_api import Page


@pytest.mark.dom
@pytest.mark.parametrize("rate", [44_100, 48_000])
@pytest.mark.parametrize("backlogged", [False, True], ids=["periodic", "delayed-checkpoint"])
def test_device_rate_checkpoint_chunks_recover_the_committed_input(
    static_page: Page, rate: int, backlogged: bool,
) -> None:
    result = static_page.evaluate("""async ({rate, backlogged}) => {
      const {TurnLedger} = await import('/capture-v62/turn-ledger.js');
      const {RecoveryStore, openRecoveryDatabase} = await import('/capture-v62/recovery-store.js');
      const name = crypto.randomUUID(), open = () => openRecoveryDatabase(name);
      const store = new RecoveryStore({open});
      await store.ready;
      const ledger = new TurnLedger(), start = Date.now() * 1000;
      const put = event => ledger.accept(event);
      const sampleAt = frame => 1000 + frame % 251;
      let database, reopened;
      try {
        put({type:'attach', source:1, epoch:'E', timeKind:'render', frameEpoch:'C', sourceEpoch:'S',
          atUs:start - 1, rate, tailUs:100000});
        put({type:'arm', id:'A', owner:'O', session:'S', mode:'hold', pressUs:start, deliveredUs:start,
          frameMapping:{epoch:'C', sourceEpoch:'S', frameLow:0, frameHigh:0, lowerKnown:true, mappingValid:true}});
        put({type:'promote', id:'A'});
        put({type:'policy', id:'A', granted:true});
        const live = Math.floor(rate * 20 / 128) * 128;
        let periods = 0, durable = 0, largestWrite = 0, worstLag = 0;
        for (let frame = 0; frame < live; frame += 128) {
          put({type:'read', source:1, rate, frameEpoch:'C', sourceEpoch:'S',
            pcm:Int16Array.from({length:128}, (_, i) => sampleAt(frame + i)),
            frameBlocks:[{firstFrame:frame, rawFirstFrame:frame, length:128, present:true}]});
          const due = backlogged ? Number(frame + 128 === live) : Math.floor((frame + 128) / (2 * rate));
          if (due > periods) {
            periods = due;
            const effect = put({type:'checkpoint', id:'A', atUs:start + (frame + 128) * 1e6 / rate})
              .find(effect => effect.type === 'checkpoint');
            if (!effect || !await store.checkpoint(effect)) throw Error('checkpoint write did not commit');
            put({type:'checkpoint-ack', id:'A', checkpointRevision:effect.revision, committed:true});
            durable = effect.raw.end;
            largestWrite = Math.max(largestWrite, effect.raw.pcm.byteLength);
          }
          worstLag = Math.max(worstLag, frame + 128 - durable);
        }
        database = await open();
        const rows = await new Promise((resolve, reject) => {
          const tx = database.transaction('checkpoint-pcm', 'readonly');
          const request = tx.objectStore('checkpoint-pcm').index('turn').getAll('A');
          tx.oncomplete = () => resolve(request.result);
          tx.onabort = () => reject(tx.error);
        });
        let through = 0, mismatch = null, largestChunk = 0;
        for (const row of rows) {
          if (row.first !== through) throw Error('stored chunks are not contiguous');
          largestChunk = Math.max(largestChunk, row.pcm.byteLength);
          for (const sample of row.pcm) {
            if (sample !== sampleAt(through)) mismatch ??= through;
            through++;
          }
        }
        database.close();
        store.close();
        reopened = new RecoveryStore({open});
        await reopened.ready;
        const recovered = await reopened.recoverCheckpoint('A');
        const recoveredMismatch = recovered?.raw?.pcm.findIndex((sample, i) => sample !== sampleAt(i));
        return {rate, live, durable, through, worstLag, largestWrite, largestChunk, mismatch,
          recoveredEnd:recovered?.raw?.end, recoveredMismatch, chunks:rows.length};
      } finally {
        database?.close();
        store.close();
        reopened?.close();
        indexedDB.deleteDatabase(name);
      }
    }""", {"rate": rate, "backlogged": backlogged})
    print("DEVICE_RATE_CHECKPOINT_STORAGE", result, flush=True)
    if not backlogged:
        assert result["worstLag"] <= 2 * rate, result
        assert result["live"] - result["durable"] <= 2 * rate, result
    assert result["through"] == result["durable"] == result["recoveredEnd"], result
    assert result["mismatch"] is None, result
    assert result["recoveredMismatch"] == -1, result
    assert result["largestChunk"] <= 64 * 1024, result
    assert result["largestWrite"] <= 2 * math.ceil(rate * 2.048), result
