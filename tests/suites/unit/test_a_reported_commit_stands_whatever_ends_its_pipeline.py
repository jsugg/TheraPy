"""From `committed` on an attempt is the conversation: nothing can fail it (C2 R1).

The pipeline's task ending is how an attempt learns it failed, and that task goes on
ending long after a commit reported: a conversation that later dies is not a start
that failed, and the takeover it began must not read as one.
"""

from __future__ import annotations

import asyncio

from therapy.voice.promotion import Promotion


def test_a_failure_after_the_commit_changes_nothing() -> None:
    async def scenario() -> tuple[str | None, str | None]:
        promotion = Promotion()
        taken_over: list[str] = []
        promotion.watch(lambda: False, lambda: taken_over.append("took over"))
        promotion.commit()
        assert await promotion.built() is None
        promotion.committed()

        promotion.fail("RuntimeError")

        assert taken_over == ["took over"]
        return promotion.failure, await promotion.until_settled()

    assert asyncio.run(scenario()) == (None, None)


def test_a_failure_before_the_commit_settles_the_attempt_as_failed() -> None:
    async def scenario() -> tuple[str | None, str | None]:
        promotion = Promotion()
        promotion.fail("RuntimeError")
        return promotion.failure, await promotion.until_settled()

    assert asyncio.run(scenario()) == ("RuntimeError", "RuntimeError")
