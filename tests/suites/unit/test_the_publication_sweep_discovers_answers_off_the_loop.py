"""Main's publication scan stays bounded, off-loop and alive after failures."""

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass
from typing import Final, cast

from therapy.memory import store as store_module
from therapy.voice.push import NOBODY, Landing, PushLedger
from therapy.voice.workers import recovery

_EVERY_S: Final = 0.01
_WITHIN_S: Final = 2.0


@dataclass(frozen=True, slots=True)
class _Publication:
    """What a page of the scan holds, where the store does not define it yet."""

    assistant_turn_id: int
    session_id: str
    client_turn_ids: tuple[str, ...]
    eligible_at: str

    @property
    def cursor(self) -> tuple[str, int]:
        return self.eligible_at, self.assistant_turn_id


class _HandOffFailed(RuntimeError):
    pass


def test_publication_sweep_pages_off_loop_and_outlives_failures() -> None:
    """A refused read or hand-off costs one pass, never the scanner.

    Observation window: start until assistant 3 is handed off, bounded two seconds;
    close is followed by two loop turns and one final read-count observation.
    """
    sweep_type = getattr(recovery, "PublicationSweep", None)
    assert sweep_type is not None, "main has no durable publication scanner"
    publication_type = cast(
        "type[_Publication]",
        getattr(store_module, "PushEligibleReply", _Publication),
    )
    loop_thread = threading.get_ident()
    query_threads: list[int] = []
    query_limits: list[int] = []
    query_times: list[float] = []
    pages: list[Exception | list[_Publication]] = [
        OSError("SQLite temporarily unavailable"),
        [
            publication_type(1, "s", (), "2026-11-14T00:00:00+00:00"),
            publication_type(2, "s", (), "2026-11-14T00:00:01+00:00"),
        ],
        [publication_type(3, "s", (), "2026-11-14T00:00:02+00:00")],
    ]
    found: list[int] = []
    reports: list[tuple[str, Exception]] = []

    def read(after: tuple[str, int] | None, limit: int) -> list[_Publication]:
        del after
        query_threads.append(threading.get_ident())
        query_limits.append(limit)
        query_times.append(
            asyncio.run_coroutine_threadsafe(_loop_time(), loop).result()
        )
        page = pages.pop(0) if pages else []
        if isinstance(page, Exception):
            raise page
        return page

    async def _loop_time() -> float:
        return asyncio.get_running_loop().time()

    async def scenario() -> None:
        nonlocal loop
        loop = asyncio.get_running_loop()
        reached = asyncio.Event()

        def hand_off(publication: object) -> None:
            assistant = cast("_Publication", publication).assistant_turn_id
            if assistant == 1:
                raise _HandOffFailed("first publication")
            found.append(assistant)
            if assistant == 3:
                reached.set()

        def report(what: str, exc: Exception) -> None:
            reports.append((what, exc))

        sweep = sweep_type(
            publications=read,
            every_s=_EVERY_S,
            found=hand_off,
            report=report,
            page_size=2,
        )
        sweep.start()
        await asyncio.wait_for(reached.wait(), _WITHIN_S)
        sweep.close()
        reads_at_close = len(query_threads)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert len(query_threads) == reads_at_close

    loop: asyncio.AbstractEventLoop
    asyncio.run(scenario())

    print(
        f"[publication sweep] found={found} reports={[name for name, _ in reports]} "
        f"limits={query_limits} query_threads={query_threads}"
    )
    assert found == [2, 3]
    assert [name for name, _ in reports] == ["publications", "found"]
    assert all(thread != loop_thread for thread in query_threads)
    assert query_limits
    assert set(query_limits) == {2}
    assert all(
        later - earlier <= 1.0
        for earlier, later in zip(query_times, query_times[1:], strict=False)
    )


def test_one_sweep_page_attempts_once_per_session() -> None:
    """A full repair page lands before its one per-session push attempt.

    Observation window: all three handoffs and their push settlement, each bounded by
    two seconds through `asyncio.wait_for`.
    """
    session_id = "one-session"
    page = [
        store_module.PushEligibleReply(
            i, session_id, (f"u-{i}",), f"2026-11-14T00:00:0{i}+00:00"
        )
        for i in range(1, 4)
    ]
    handed: list[int] = []
    sends: list[str] = []

    def read(
        after: tuple[str, int] | None, limit: int
    ) -> list[store_module.PushEligibleReply]:
        del limit
        return page if after is None else []

    async def scenario() -> None:
        reached = asyncio.Event()
        ledger = PushLedger(lambda session: sends.append(session) or 1)

        def found(publication: store_module.PushEligibleReply) -> None:
            handed.append(publication.assistant_turn_id)
            assert ledger.land(
                Landing(
                    slot="publication-scan",
                    sequence=publication.assistant_turn_id,
                    session_id=publication.session_id,
                    assistant_turn_ids=(publication.assistant_turn_id,),
                    turn_ids=publication.client_turn_ids,
                ),
                NOBODY,
            )
            if len(handed) == len(page):
                reached.set()

        sweep = recovery.PublicationSweep(
            publications=read,
            every_s=_EVERY_S,
            found=found,
            report=lambda _what, _exc: None,
            page_size=len(page),
        )
        sweep.start()
        await asyncio.wait_for(reached.wait(), _WITHIN_S)
        await asyncio.wait_for(ledger.settled("publication-scan"), _WITHIN_S)
        sweep.close()

    asyncio.run(scenario())
    print(f"[one page one attempt] handed={handed} sends={sends}")
    assert handed == [1, 2, 3]
    assert sends == [session_id]


def test_a_failed_publication_handoff_retries_after_the_cursor_advances() -> None:
    """A failed handoff retries independently after durable scanning moves on.

    Observation window: assistant 1's successful second handoff, bounded two seconds;
    close follows that positive witness before cursor history is inspected.
    """
    publication = store_module.PushEligibleReply(
        1, "session", ("u",), "2026-11-14T00:00:01+00:00"
    )
    cursors: list[tuple[str, int] | None] = []
    attempts = 0

    def read(
        after: tuple[str, int] | None, limit: int
    ) -> list[store_module.PushEligibleReply]:
        del limit
        cursors.append(after)
        return [publication] if after is None else []

    async def scenario() -> None:
        nonlocal attempts
        retried = asyncio.Event()

        def found(item: store_module.PushEligibleReply) -> None:
            nonlocal attempts
            assert item is publication
            attempts += 1
            if attempts == 1:
                raise _HandOffFailed("first handoff")
            retried.set()

        sweep = recovery.PublicationSweep(
            publications=read,
            every_s=_EVERY_S,
            found=found,
            report=lambda _what, _exc: None,
            page_size=1,
        )
        sweep.start()
        await asyncio.wait_for(retried.wait(), _WITHIN_S)
        sweep.close()

    asyncio.run(scenario())
    print(f"[failed handoff retry] attempts={attempts} cursors={cursors}")
    assert attempts == 2
    assert cursors[0] is None
    assert set(cursors[1:]) == {publication.cursor}


def test_a_persistent_handoff_failure_never_pins_later_pages() -> None:
    """A failed item retries independently while the durable cursor keeps advancing.

    Observation window: the failing item reaches its third attempt, bounded two
    seconds. Every later item must have handed off by then, including rows beyond the
    first page. Reddening value: assistants 3-6 remain undiscovered because assistant
    1 pins the cursor at the first page.
    """
    publications = [
        store_module.PushEligibleReply(
            assistant_turn_id,
            "session",
            (f"u-{assistant_turn_id}",),
            f"2026-11-14T00:00:0{assistant_turn_id}+00:00",
        )
        for assistant_turn_id in range(1, 7)
    ]
    handed: list[int] = []
    failed_attempts = 0

    def read(
        after: tuple[str, int] | None, limit: int
    ) -> list[store_module.PushEligibleReply]:
        start = 0
        if after is not None:
            start = next(
                index + 1
                for index, publication in enumerate(publications)
                if publication.cursor == after
            )
        return publications[start : start + limit]

    async def scenario() -> None:
        nonlocal failed_attempts
        three_failures = asyncio.Event()

        def found(publication: store_module.PushEligibleReply) -> None:
            nonlocal failed_attempts
            if publication.assistant_turn_id == 1:
                failed_attempts += 1
                if failed_attempts == 3:
                    three_failures.set()
                raise _HandOffFailed("persistent handoff")
            handed.append(publication.assistant_turn_id)

        sweep = recovery.PublicationSweep(
            publications=read,
            every_s=_EVERY_S,
            found=found,
            report=lambda _what, _exc: None,
            page_size=2,
        )
        sweep.start()
        await asyncio.wait_for(three_failures.wait(), _WITHIN_S)
        sweep.close()

    asyncio.run(scenario())
    print(f"[persistent handoff] failed={failed_attempts} handed={handed}")
    assert sorted(set(handed)) == [2, 3, 4, 5, 6], (
        f"a failed item starved later publications: {handed}"
    )
    assert failed_attempts >= 3, "the failed publication was not retried"


def test_retry_capacity_backpressures_without_losing_later_publications() -> None:
    """A full retry set stops durable progress until its failures drain.

    Observation window: the first failure that cannot fit, then the final later
    publication after failures are allowed through, each bounded two seconds.
    Reddening value: the retry dictionary grows beyond its fixed cap.
    """
    cap = cast(int, getattr(recovery, "_PUBLICATION_RETRY_CAP", 256))
    publications = [
        store_module.PushEligibleReply(
            assistant_turn_id,
            "session",
            (f"u-{assistant_turn_id}",),
            f"2026-11-14T00:{assistant_turn_id // 60:02d}:{assistant_turn_id % 60:02d}+00:00",
        )
        for assistant_turn_id in range(1, cap + 3)
    ]
    failing = True
    handed: list[int] = []
    reports: list[str] = []
    reads: list[tuple[str, int] | None] = []
    retry_sizes: list[int] = []

    def read(
        after: tuple[str, int] | None, limit: int
    ) -> list[store_module.PushEligibleReply]:
        reads.append(after)
        start = 0
        if after is not None:
            start = next(
                index + 1
                for index, publication in enumerate(publications)
                if publication.cursor == after
            )
        return publications[start : start + limit]

    async def scenario() -> None:
        nonlocal failing
        overflow_attempted = asyncio.Event()
        last_handed = asyncio.Event()

        def found(publication: store_module.PushEligibleReply) -> None:
            if failing and publication.assistant_turn_id <= cap + 1:
                if publication.assistant_turn_id == cap + 1:
                    overflow_attempted.set()
                raise _HandOffFailed("capacity fixture")
            handed.append(publication.assistant_turn_id)
            if publication.assistant_turn_id == cap + 2:
                last_handed.set()

        sweep = recovery.PublicationSweep(
            publications=read,
            every_s=_EVERY_S,
            found=found,
            report=lambda what, _exc: reports.append(what),
            page_size=cap,
        )
        sweep.start()
        await asyncio.wait_for(overflow_attempted.wait(), _WITHIN_S)
        retry_sizes.append(len(sweep._retries))  # pyright: ignore[reportPrivateUsage]
        failing = False
        await asyncio.wait_for(last_handed.wait(), _WITHIN_S)
        retry_sizes.append(len(sweep._retries))  # pyright: ignore[reportPrivateUsage]
        sweep.close()

    asyncio.run(scenario())
    cursor_before_overflow = publications[cap - 1].cursor
    print(
        f"[retry cap] sizes={retry_sizes} reports={len(reports)} "
        f"cap_reports={reports.count('publication_retry_capacity')} "
        f"overflow_cursor_reads={reads.count(cursor_before_overflow)} "
        f"last_handed={cap + 2 in handed}"
    )
    assert retry_sizes[0] <= cap, f"retry set exceeded {cap}: {retry_sizes}"
    assert reports.count("publication_retry_capacity") == 1
    assert cursor_before_overflow in reads, "the full retry set did not back-pressure"
    assert cap + 1 in handed, "the first unretained failure was lost"
    assert cap + 2 in handed, "a later publication was lost behind retry pressure"
    assert retry_sizes[-1] <= cap
