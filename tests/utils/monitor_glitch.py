"""Test-owned sink glitch for a harness source monitor's PCM stream."""

from __future__ import annotations

import json
from typing import Final, Literal, TypedDict

type GlitchKind = Literal["insert", "drop"]


class GlitchPlan(TypedDict):
    """Insert or drop `samples` at stimulus index `at` (0 = first nonzero sample)."""

    kind: GlitchKind
    at: int
    samples: int


_INJECTOR: Final = r"""
(() => {
  const PROCESSOR = __PROCESSOR__;
  const NativeAudioWorkletNode = window.AudioWorkletNode;
  const NativeInt16Array = window.Int16Array;
  const onmessage = Object.getOwnPropertyDescriptor(MessagePort.prototype, "onmessage");
  // `delivered` counts what the monitor's handler saw, so `appliedAt` is a monitor index.
  const glitch = { plan: null, stimulusIndex: -1, dropLeft: 0, delivered: 0, appliedAt: null };
  window.__monitorGlitch = glitch;
  const splice = (chunk) => {
    const output = [];
    for (const sample of chunk) {
      if (glitch.dropLeft > 0) {
        glitch.dropLeft -= 1;
        continue;
      }
      if (glitch.stimulusIndex < 0 && sample !== 0) glitch.stimulusIndex = 0;
      if (glitch.appliedAt === null && glitch.stimulusIndex === glitch.plan.at) {
        glitch.appliedAt = glitch.delivered + output.length;
        if (glitch.plan.kind === "drop") {
          glitch.dropLeft = glitch.plan.samples - 1;
          continue;
        }
        for (let index = 0; index < glitch.plan.samples; index += 1) output.push(0);
      }
      output.push(sample);
      if (glitch.stimulusIndex >= 0) glitch.stimulusIndex += 1;
    }
    glitch.delivered += output.length;
    return NativeInt16Array.from(output);
  };
  window.AudioWorkletNode = new Proxy(NativeAudioWorkletNode, {
    construct(target, args) {
      const node = Reflect.construct(target, args, target);
      if (String(args[1] || "") !== PROCESSOR) return node;
      const port = node.port;
      Object.defineProperty(port, "onmessage", {
        configurable: true,
        get: () => onmessage.get.call(port),
        set: (handler) => onmessage.set.call(port, typeof handler !== "function"
          ? handler
          : (event) => {
            const armed = glitch.plan !== null
              && window.__ac1Probe?.scenario?.started === true
              && event.data instanceof NativeInt16Array;
            if (!armed) {
              glitch.delivered += event.data?.length ?? 0;
              return handler.call(port, event);
            }
            return handler.call(port, { data: splice(event.data) });
          }),
      });
      return node;
    },
  });
  window.__monitorGlitchInstalled = true;
})();
"""


def monitor_glitch_injector(processor: str) -> str:
    """Return an init script that splices a planned glitch into one monitor's stream.

    Install it BEFORE the probe, so the probe's captured `AudioWorkletNode` is this
    proxy. Arm it with `window.__monitorGlitch.plan = <GlitchPlan>` before the
    scenario starts; the glitch lands once, counted from the stimulus's first
    nonzero sample after `window.__ac1Probe.scenario.started`.

    Args:
        processor: The monitor's registered AudioWorklet processor name.

    Returns:
        The JavaScript init script.
    """
    return _INJECTOR.replace("__PROCESSOR__", json.dumps(processor))
