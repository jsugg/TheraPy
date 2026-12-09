"""A scenario's finalizers finish before its event loop is closed."""

import subprocess
import sys
import textwrap
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar

from tests.utils.voice_pipeline_scenario import finalizing_runner


def test_the_scenario_and_its_finalizer_drain_share_one_loop() -> None:
    # The old-way control deliberately leaves an orphan; contain it in a child.
    probe = textwrap.dedent(
        """
        import asyncio
        import uuid
        import pytest
        from therapy.integrations.pipecat import pipeline
        from therapy.memory.finalizer import register_session_finalizer
        from therapy.voice import live
        from tests.utils.voice_pipeline_scenario import finalizing_runner

        real_drain = pipeline.drain_session_finalizers
        finished = []
        other_stopped = []
        loop = grace = None

        async def observed_drain(timeout):
            if asyncio.get_running_loop() is loop:
                assert other_stopped == [True], "unrelated work survived into the drain"
                grace.set()
            await real_drain(timeout)

        pipeline.drain_session_finalizers = observed_drain

        async def scenario():
            global loop, grace
            loop = asyncio.get_running_loop()
            grace = asyncio.Event()
            entered = asyncio.Event()
            producer_entered = asyncio.Event()
            other_entered = asyncio.Event()

            async def finalize(name):
                entered.set()
                await grace.wait()
                finished.append(name)

            def register(name):
                session = uuid.uuid4().hex
                register_session_finalizer(session, live.claim(session), finalize(name))

            async def producer():
                producer_entered.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    register('late')
                    await asyncio.sleep(0)

            async def unrelated_work():
                other_entered.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    other_stopped.append(True)

            asyncio.create_task(producer(), name='therapy-pipecat-pipeline')
            asyncio.create_task(unrelated_work(), name='test-tts-1')
            register('initial')
            await entered.wait()
            await producer_entered.wait()
            await other_entered.wait()
            assert finished == []
            return 42

        closing_pending = []
        real_close = asyncio.Runner.close

        def observed_close(runner):
            closing_pending.append([
                task.get_name() for task in asyncio.all_tasks(runner.get_loop())
            ])
            return real_close(runner)

        asyncio.Runner.close = observed_close
        with finalizing_runner(0.1) as runner:
            result = runner.run(scenario())
        asyncio.Runner.close = real_close
        assert closing_pending == [[]], closing_pending
        assert result == 42
        assert sorted(finished) == ['initial', 'late']

        finished.clear()
        assert asyncio.run(scenario()) == 42
        with pytest.raises(TimeoutError, match='Session finalization did not finish in time'):
            asyncio.run(pipeline.drain_session_finalizers(0.1))
        assert finished == []
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_the_scenario_inherits_context_set_after_its_runner_was_created() -> None:
    value = ContextVar("scenario_caller_value", default="outside")

    @contextmanager
    def caller_scope(label: str) -> Generator[None, None, None]:
        token = value.set(label)
        try:
            yield
        finally:
            value.reset(token)

    async def scenario() -> str:
        return value.get()

    with finalizing_runner(5.0) as runner:
        with caller_scope("first"):
            assert runner.run(scenario()) == "first"
        with caller_scope("second"):
            assert runner.run(scenario()) == "second"
    assert value.get() == "outside"
