"""The selected real provider call can finish only after release or cancellation."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest


async def _wait_until_engaged(directory: Path) -> None:
    async with asyncio.timeout(1):
        while not (directory / "engaged").is_file():
            await asyncio.sleep(0.005)


def test_selected_distill_response_waits_and_foreground_passes(
    tmp_path: Path,
) -> None:
    async def exercise() -> None:
        from tests.utils.ac12_distill_gate import DistillGate, ProviderAttempt

        gate = DistillGate(tmp_path)
        gate.arm("worker-1", "the first conversation")
        selected = ProviderAttempt(
            "worker-1", "distill", "trace", "span", "User: the first conversation"
        )
        returned = asyncio.Event()

        async def provider_call() -> str:
            returned.set()
            return "real provider response"

        task = asyncio.create_task(gate.run(selected, provider_call, timeout_s=2))
        try:
            await asyncio.wait_for(returned.wait(), timeout=1)
            await _wait_until_engaged(tmp_path)
            assert not task.done()
            assert gate.engaged("worker-1", "trace", "span")
            assert not gate.engaged("worker-1", "other", "span")

            for other in (
                selected._replace(operation="reply"),
                selected._replace(worker="worker-2"),
                selected._replace(user="another conversation"),
                selected._replace(span_id="another distill"),
            ):
                assert (
                    await asyncio.wait_for(
                        gate.run(other, provider_call, timeout_s=2), timeout=0.5
                    )
                    == "real provider response"
                )
            assert not task.done()

            gate.release()
            assert await asyncio.wait_for(task, timeout=0.5) == "real provider response"
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(exercise())


@pytest.mark.parametrize("provider_pending", [True, False])
def test_distill_gate_propagates_production_cancellation(
    tmp_path: Path,
    provider_pending: bool,
) -> None:
    async def exercise() -> None:
        from tests.utils.ac12_distill_gate import DistillGate, ProviderAttempt

        gate = DistillGate(tmp_path)
        gate.arm("worker-1", "first")
        selected = ProviderAttempt("worker-1", "distill", "trace", "span", "first")
        reached_provider = asyncio.Event()
        cancelled_provider = asyncio.Event()

        async def provider_call() -> str:
            reached_provider.set()
            if provider_pending:
                try:
                    await asyncio.Future[None]()
                except asyncio.CancelledError:
                    cancelled_provider.set()
                    raise
            return "response"

        task = asyncio.create_task(gate.run(selected, provider_call, timeout_s=2))
        try:
            await asyncio.wait_for(reached_provider.wait(), timeout=1)
            await _wait_until_engaged(tmp_path)
            assert not task.done()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=0.5)
            assert cancelled_provider.is_set() == provider_pending
            assert not (tmp_path / "release").exists()
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(exercise())


def test_distill_gate_has_a_finite_wait(tmp_path: Path) -> None:
    async def exercise() -> None:
        from tests.utils.ac12_distill_gate import DistillGate, ProviderAttempt

        gate = DistillGate(tmp_path)
        gate.arm("worker-1", "first")
        selected = ProviderAttempt("worker-1", "distill", "trace", "span", "first")

        async def provider_call() -> str:
            return "response"

        with pytest.raises(TimeoutError, match="AC-12 distill gate"):
            await asyncio.wait_for(
                gate.run(selected, provider_call, timeout_s=0.05), timeout=1
            )

    asyncio.run(exercise())
