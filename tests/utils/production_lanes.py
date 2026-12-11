"""Which e2e server fixtures run a production stack, and how many workers each gets.

A production-mode server is a whole stack (main, the inference service, its
conversation workers and their children), so two of them alive in one pytest
process are two stacks inside one 5 GiB container. The shard runner therefore
keeps each kind in shards of its own (spec C2 §8 H1), and learns which node
uses which kind from the report `kind_report_lines` prints at collection when
`KIND_REPORT_ENV` is set.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Final

#: Conversation workers per production fixture (spec C2 §8 H4). The two-worker
#: carriers (A/B, the third device) run on `real_voice_server`; exact-audio and
#: the native diagnostic answer one conversation at a time. H4 puts
#: `supervised_fault_server` at one, but its C1 carrier watches two worker loops
#: (`test_each_conversation_worker_loop_is_watched_from_outside_the_process.py`,
#: `_WORKERS = 2`), so it keeps two; H1 already keeps that stack alone in its shard.
#: `lifecycle_fault_server` (H5) hosts the lifecycle carriers, which need two.
#: `queued_voice_fault_server` is `supervised_fault_server` with a 90 s reply
#: batch bound for the queued-reply carrier, whose two conversations need two.
#: `due_time_fault_server` is `supervised_fault_server` with a 40 s reply batch
#: suspect time for the due-time carrier, whose two conversations need two.
#: `production_cold_server` is reached the instant it answers `/health` (AC-13's
#: production cold variant, C2 S12); its one connect needs one worker.
LANE_VOICE_WORKERS: Final[Mapping[str, int]] = {
    "real_voice_server": 2,
    "supervised_fault_server": 2,
    "queued_voice_fault_server": 2,
    "due_time_fault_server": 2,
    "lifecycle_fault_server": 2,
    "exact_audio_server": 1,
    "native_capture_diagnostic_server": 1,
    "production_cold_server": 1,
}
PRODUCTION_SERVER_KINDS: Final = tuple(LANE_VOICE_WORKERS)

KIND_REPORT_ENV: Final = "THERAPY_E2E_REPORT_PRODUCTION_KINDS"
#: Spelled again in `tests/scripts/run_e2e_shards.py`, which runs as a script
#: outside the `tests` package; `test_e2e_shards.py` pins the two together.
KIND_REPORT_HEADER: Final = "E2E_PRODUCTION_SERVERS"
KIND_REPORT_LINE: Final = "E2E_PRODUCTION_SERVER"


def production_kinds_of(fixturenames: Iterable[str]) -> tuple[str, ...]:
    """The production server kinds among a node's fixture closure."""
    names = frozenset(fixturenames)
    return tuple(kind for kind in PRODUCTION_SERVER_KINDS if kind in names)


def kind_report_lines(items: Iterable[tuple[str, Iterable[str]]]) -> list[str]:
    """One header naming the item count, then one line per node that starts a kind.

    `items` pairs each node id with its fixture closure (`item.fixturenames`,
    which already holds every fixture the node reaches through others, such as
    `voice_page` -> `real_voice_server`). The count lets the runner refuse a
    report that does not cover the collection it parsed.
    """
    collected = [(node_id, production_kinds_of(names)) for node_id, names in items]
    lines = [f"{KIND_REPORT_HEADER} items={len(collected)}"]
    lines.extend(
        f"{KIND_REPORT_LINE} {','.join(kinds)} {node_id}"
        for node_id, kinds in collected
        if kinds
    )
    return lines
