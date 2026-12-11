"""Controls for the VOID path through the shard runner; never part of the lane.

`tests/scripts/run_e2e_shards.py` leaves these nodes out of the lane
(`CONTROL_FILES`) and runs one only when it is named with `--node`, so no gate
ever meets a void it forced. Each is the whole chain a real carrier's void
travels: the emitter, the worker's certifier, the JUnit property, pytest's exit
and the runner's verdict.

- Positive: a precondition void with nothing gated yet. Its shard ends VOID (98)
  with its "declared precondition" line.
- Negative: a void declared while a red unwinds. The worker refuses it (N2), so
  its shard ends red (1).

Neither asks the product anything: the declaration is the whole stimulus.
"""

from __future__ import annotations

from tests.utils.gate_void import declare_void


def test_a_declared_precondition_void_ends_its_shard_void() -> None:
    declare_void(
        "precondition",
        "forced control: the scenario was never built",
        {"control": "positive"},
        pending={},
        explains={},
    )


def test_a_void_declared_while_a_red_unwinds_ends_its_shard_red() -> None:
    try:
        raise AssertionError("forced control: the product answered wrong")
    finally:
        declare_void(
            "precondition",
            "forced control: a void over a red",
            {"control": "negative"},
            pending={},
            explains={},
        )
