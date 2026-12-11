"""Real-browser controls for the synthetic-source delivery witness."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import pytest
from playwright.sync_api import Page, Route

from tests.utils.source_delivery_witness import (
    SOURCE_DELIVERY_WITNESS_JS,
    judge_source_delivery,
)

pytestmark = pytest.mark.dom


def _blank_page(load_ui: Callable[..., Page]) -> Page:
    page = load_ui()

    def serve(route: Route) -> None:
        route.fulfill(status=200, content_type="text/html", body="<!doctype html>")

    page.route("http://localhost/**", serve)
    page.add_init_script(SOURCE_DELIVERY_WITNESS_JS)
    page.goto("http://localhost/source-delivery-witness")
    return page


def test_an_uninterrupted_source_has_no_stall_at_the_middle_break(
    load_ui: Callable[..., Page],
) -> None:
    page = _blank_page(load_ui)
    result = cast(
        "dict[str, object]",
        page.evaluate(
            """async () => {
              const NativeAudioWorkletNode = window.AudioWorkletNode;
              const context = new AudioContext({ sampleRate: 16000 });
              const driver = context.createConstantSource();
              const gain = context.createGain();
              gain.gain.value = 0;
              driver.connect(gain).connect(context.destination);
              const witness = installSourceDeliveryWitness(
                context, gain, NativeAudioWorkletNode,
              );
              await witness.ready;
              await context.resume();
              driver.start();
              // This timer is the 1.5 s uninterrupted control stimulus.
              await new Promise((resolve) => setTimeout(resolve, 1500));
              const snapshot = await witness.snapshot();
              await context.close();
              return {
                snapshot,
                breakFrame: snapshot.frames[Math.floor(snapshot.frames.length / 2)],
              };
            }"""
        ),
    )

    verdict = judge_source_delivery(
        cast("dict[str, object]", result["snapshot"]),
        rate=16_000,
        break_frame=cast("int", result["breakFrame"]),
    )
    assert verdict.void is False
    assert verdict.reason == "no_stall_at_break"


def test_suspending_the_source_records_a_stall_at_the_break(
    load_ui: Callable[..., Page],
) -> None:
    page = _blank_page(load_ui)
    result = cast(
        "dict[str, object]",
        page.evaluate(
            """async () => {
              const NativeAudioWorkletNode = window.AudioWorkletNode;
              const context = new AudioContext({ sampleRate: 16000 });
              const driver = context.createConstantSource();
              const gain = context.createGain();
              gain.gain.value = 0;
              driver.connect(gain).connect(context.destination);
              const witness = installSourceDeliveryWitness(
                context, gain, NativeAudioWorkletNode,
              );
              await witness.ready;
              await context.resume();
              driver.start();
              await new Promise((resolve) => setTimeout(resolve, 250));
              const breakFrame = Math.round(context.currentTime * context.sampleRate);
              await context.suspend();
              // This 150 ms suspension is the negative-control stimulus.
              await new Promise((resolve) => setTimeout(resolve, 150));
              await context.resume();
              await new Promise((resolve) => setTimeout(resolve, 250));
              const snapshot = await witness.snapshot();
              await context.close();
              return { snapshot, breakFrame };
            }"""
        ),
    )

    verdict = judge_source_delivery(
        cast("dict[str, object]", result["snapshot"]),
        rate=16_000,
        break_frame=cast("int", result["breakFrame"]),
    )
    assert verdict.void is True
    assert verdict.reason == "source_stalled_at_break"
    nearest = cast("dict[str, float]", verdict.evidence["nearest_stall"])
    assert nearest["late_ms"] >= 100
