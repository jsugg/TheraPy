"""The AC-1 observer copies render PCM before the worker returns its buffers."""

from __future__ import annotations

import pytest
from playwright.sync_api import Page

from tests.suites.e2e.test_press_at_t0_delivers_exact_audio import AC1_PROBE

pytestmark = pytest.mark.dom


def test_frame_batches_reach_the_worker_without_observer_errors(static_page: Page) -> None:
    static_page.add_script_tag(content=AC1_PROBE)
    result = static_page.evaluate(
        """async () => {
          const {RenderBatcher} = await import('/capture-v62/render-batcher.js');
          const worker = new Worker('/capture-v62/mic-capture-worker.js', {type:'module'});
          const channel = new MessageChannel();
          const errors = [];
          worker.addEventListener('error', event => errors.push(event.message));
          let returned = false;
          let finish;
          const done = new Promise(resolve => { finish = resolve; });
          let observe;
          const observed = new Promise(resolve => { observe = resolve; });
          worker.addEventListener('message', ({data}) => {
            if (data.type === 'probe-render-batch') observe();
          });
          channel.port1.onmessage = ({data}) => {
            if (data.type === 'give-back') { returned = true; finish(); }
          };
          try {
            worker.postMessage({type:'attach', source:1, port:channel.port2, rate:16000,
              timeKind:'render', frameClock:true, frameEpoch:'e', sourceEpoch:'s',
              atUs:0, epoch:'source'}, [channel.port2]);
            channel.port1.postMessage({type:'render-open', protocolVersion:4, sequence:1,
              source:1, sourceEpoch:'s', frameEpoch:'e', firstContextFrame:0, rate:16000});
            const batcher = new RenderBatcher({post:(batch, transfer) => {
              channel.port1.postMessage({...batch, type:'render-batch', protocolVersion:4,
                sequence:2, source:1, sourceEpoch:'s', frameEpoch:'e'}, transfer);
            }});
            batcher.push(new Float32Array(64).fill(0.25), 0, 64, 0);
            batcher.push(new Float32Array(96).fill(-0.25), 64, 96, 64);
            batcher.end();
            await Promise.race([Promise.all([done, observed]),
              new Promise(resolve => setTimeout(resolve, 2000))]);
            const runs = window.__ac1Probe.workletRuns;
            return {returned, errors, workerErrors:window.__ac1Probe.capture.workerErrors,
              pcm:runs.flatMap(run => run.chunks.flatMap(chunk => Array.from(chunk)))};
          } finally {
            worker.terminate();
            channel.port1.close();
          }
        }"""
    )
    assert result["errors"] == [], result
    assert result["workerErrors"] == [], result
    assert result["returned"] is True, result
    assert result["pcm"] == [8191] * 64 + [-8192] * 96, result
