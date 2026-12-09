"""Never-zero index-ramp clips and segment decoding for capture-loss diagnostics.

A WAV fixture that leads with silence cannot show a lost prefix: lost zeros look
like rendered zeros. A ramp whose sample value encodes its own index makes every
lost or stalled sample visible once the recording is decoded into segments.
"""

from __future__ import annotations

import base64
import io
import math
import struct
import wave
from collections.abc import Sequence
from typing import Final, TypedDict, cast

RATE: Final = 16_000
PERIOD: Final = 32_767


class Segment(TypedDict):
    start: int
    length: int
    kind: str
    source_index: int | None


def ramp_wav(samples: int, offset: int) -> str:
    """Return a mono 16 kHz WAV whose samples are -(1 + index), never zero."""
    frames = bytearray()
    for index in range(samples):
        value = -(1 + (offset + index) % PERIOD)
        frames.extend(value.to_bytes(2, "little", signed=True))
    output = io.BytesIO()
    with wave.open(output, "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(RATE)
        target.writeframes(frames)
    return base64.b64encode(output.getvalue()).decode("ascii")


def decode_pcm(encoded: str) -> list[int]:
    raw = base64.b64decode(encoded)
    return list(struct.unpack(f"<{len(raw) // 2}h", raw))


def source_index(value: int) -> int | None:
    return None if value == 0 else -value - 1


def segments(run: list[int]) -> list[Segment]:
    """Collapse a recording into zero runs and contiguous ramp runs."""
    out: list[Segment] = []
    index = 0
    total = len(run)
    while index < total:
        if run[index] == 0:
            end = index
            while end < total and run[end] == 0:
                end += 1
            out.append(
                {
                    "start": index,
                    "length": end - index,
                    "kind": "zero",
                    "source_index": None,
                }
            )
            index = end
            continue
        first = source_index(run[index])
        assert first is not None
        end = index + 1
        while (
            end < total
            and run[end] != 0
            and source_index(run[end]) == (first + (end - index)) % PERIOD
        ):
            end += 1
        out.append(
            {
                "start": index,
                "length": end - index,
                "kind": "ramp",
                "source_index": first,
            }
        )
        index = end
    return out


class RampReading(TypedDict):
    prefix_lost: int | None
    a_kept: int
    a_stalls: list[str]
    b_intact: bool
    segments: list[Segment]


def read_ramp(
    run: list[int], a_samples: int, b_offset: int, b_samples: int
) -> RampReading:
    """Summarise prefix loss, stalls inside A and B integrity for one recording."""
    parts = segments(run)
    a_parts = [
        part
        for part in parts
        if part["kind"] == "ramp"
        and part["source_index"] is not None
        and part["source_index"] < a_samples
    ]
    stalls: list[str] = []
    for position, part in enumerate(parts[1:-1], start=1):
        before = parts[position - 1]
        after = parts[position + 1]
        if (
            part["kind"] == "zero"
            and before["kind"] == "ramp"
            and after["kind"] == "ramp"
            and after["source_index"] is not None
            and after["source_index"] < a_samples
        ):
            stalls.append(f"{part['length']}@{after['source_index']}")
    b_intact = any(
        part["kind"] == "ramp"
        and part["source_index"] == b_offset
        and part["length"] == b_samples
        for part in parts
    )
    return {
        "prefix_lost": a_parts[0]["source_index"] if a_parts else None,
        "a_kept": sum(part["length"] for part in a_parts),
        "a_stalls": stalls,
        "b_intact": b_intact,
        "segments": parts[:16],
    }


#: The capture sink's start-up window (spec Decisions 2026-10-09, AC-1 option C).
STARTUP_WINDOW_SAMPLES = 800
#: One 10 ms source buffer at 16 kHz: the unit the browser's sink inserts.
SOURCE_BUFFER_SAMPLES = 160
#: At most two inserted source buffers are reportable (spec Decisions 2026-10-27).
MAX_INSERT_BUFFERS = 2
#: At most one dropped source buffer is reportable (spec Decisions 2026-10-29).
MAX_REPORTED_DROPS = 1
#: The app's capture producers (`window.__therapyCaptureKind`).
CAPTURE_KINDS = ("mstp", "worklet")


class MstpStartupExtension(TypedDict):
    """Measured MSTP constructor allowance and its decision evidence."""

    samples: int
    construction_ms: float | None
    source_id: str | None
    reason: str


def mstp_startup_extension(events: object, run: object) -> MstpStartupExtension:
    """Grant only a worker-proven MSTP constructor startup extension.

    Args:
        events: Raw capture-boundary events from the browser probe.
        run: Raw selected capture run from the browser probe.

    Returns:
        The granted samples and the evidence or denial reason.
    """

    def result(
        reason: str,
        *,
        samples: int = 0,
        construction_ms: float | None = None,
        source_id: str | None = None,
    ) -> MstpStartupExtension:
        return {
            "samples": samples,
            "construction_ms": construction_ms,
            "source_id": source_id,
            "reason": reason,
        }

    if not isinstance(run, dict):
        return result("run_invalid")
    raw_run = cast("dict[object, object]", run)
    if not all(isinstance(key, str) for key in raw_run):
        return result("run_invalid")
    typed_run = cast("dict[str, object]", raw_run)
    raw_source_ids = typed_run.get("sourceIdsAtStart")
    if not isinstance(raw_source_ids, list):
        return result("run_does_not_name_exactly_one_source_at_start")
    source_ids = cast("list[object]", raw_source_ids)
    if len(source_ids) != 1:
        return result("run_does_not_name_exactly_one_source_at_start")
    source_id = source_ids[0]
    if not isinstance(source_id, str):
        return result("run_does_not_name_exactly_one_source_at_start")

    if not isinstance(events, list):
        return result("events_invalid", source_id=source_id)
    source_event: dict[str, object] | None = None
    for raw_event in cast("list[object]", events):
        if not isinstance(raw_event, dict):
            return result("events_invalid", source_id=source_id)
        event_mapping = cast("dict[object, object]", raw_event)
        if not all(isinstance(key, str) for key in event_mapping):
            return result("events_invalid", source_id=source_id)
        event = cast("dict[str, object]", event_mapping)
        if event.get("kind") == "source-created" and event.get("sourceId") == source_id:
            source_event = event
            break
    if source_event is None:
        return result("source_created_event_missing", source_id=source_id)

    raw_construction_ms = source_event.get("constructionMs")
    if isinstance(raw_construction_ms, bool) or not isinstance(
        raw_construction_ms, (int, float)
    ):
        return result("construction_ms_invalid", source_id=source_id)
    try:
        construction_ms = float(raw_construction_ms)
    except OverflowError:
        return result("construction_ms_invalid", source_id=source_id)
    if not math.isfinite(construction_ms) or construction_ms < 0:
        return result("construction_ms_invalid", source_id=source_id)

    raw_start_report = typed_run.get("startReport")
    if not isinstance(raw_start_report, dict):
        return result(
            "start_report_invalid",
            construction_ms=construction_ms,
            source_id=source_id,
        )
    start_report_mapping = cast("dict[object, object]", raw_start_report)
    if not all(isinstance(key, str) for key in start_report_mapping):
        return result(
            "start_report_invalid",
            construction_ms=construction_ms,
            source_id=source_id,
        )
    start_report = cast("dict[str, object]", start_report_mapping)
    dropped_at_start = start_report.get("droppedAtStart")
    if (
        isinstance(dropped_at_start, bool)
        or not isinstance(dropped_at_start, int)
        or dropped_at_start != 0
    ):
        return result(
            "worker_dropped_at_start",
            construction_ms=construction_ms,
            source_id=source_id,
        )

    raw_first_record = start_report.get("firstRecord")
    if not isinstance(raw_first_record, dict):
        return result(
            "first_record_invalid",
            construction_ms=construction_ms,
            source_id=source_id,
        )
    first_record = cast("dict[object, object]", raw_first_record)
    first_timestamp_us = first_record.get("timestampUs")
    if (
        isinstance(first_timestamp_us, bool)
        or not isinstance(first_timestamp_us, int)
        or first_timestamp_us < 0
    ):
        return result(
            "first_record_invalid",
            construction_ms=construction_ms,
            source_id=source_id,
        )

    raw_source_timestamps = start_report.get("sourceFirstTimestampsUs")
    if not isinstance(raw_source_timestamps, list) or not raw_source_timestamps:
        return result(
            "source_first_timestamps_invalid",
            construction_ms=construction_ms,
            source_id=source_id,
        )
    source_timestamps = cast("list[object]", raw_source_timestamps)
    if any(
        isinstance(timestamp, bool) or not isinstance(timestamp, int) or timestamp < 0
        for timestamp in source_timestamps
    ):
        return result(
            "source_first_timestamps_invalid",
            construction_ms=construction_ms,
            source_id=source_id,
        )
    if first_timestamp_us != source_timestamps[0]:
        return result(
            "first_record_is_not_source_first_frame",
            construction_ms=construction_ms,
            source_id=source_id,
        )
    duration_numerator, duration_denominator = construction_ms.as_integer_ratio()
    samples = (
        duration_numerator * 16 + duration_denominator - 1
    ) // duration_denominator
    return result(
        "granted",
        samples=samples,
        construction_ms=construction_ms,
        source_id=source_id,
    )


def producer_exactness(
    capture_kind: object,
    *,
    capture_kind_at_end: object,
    reported_inserts: int,
    reported_drops: int,
) -> dict[str, bool]:
    """Whether the reported glitches are allowed for the producer that recorded.

    `capture_kind` is read at the press, so it names the producer that recorded
    the turn; one that differs at the end could have moved the policy, and fails.
    The ruled inserts and single drop (spec Decisions 2026-10-27/29) are the
    WebAudio sink's: the worklet keeps them. The track processor reads a deep
    queue, so on it any reported insert or drop is a loss (2026-10-30).
    """
    on_mstp = capture_kind == "mstp"
    return {
        "producer_known": capture_kind in CAPTURE_KINDS,
        "producer_unchanged": capture_kind == capture_kind_at_end,
        "no_inserts_on_mstp": not on_mstp or reported_inserts == 0,
        "no_drops_on_mstp": not on_mstp or reported_drops == 0,
    }


def startup_oracle(
    run: list[int],
    a_samples: int,
    b_offset: int,
    b_samples: int,
    *,
    startup_extension_samples: int = 0,
) -> dict[str, object]:
    """AC-1 exactness from the first delivered sample (spec Decisions 2026-10-09/27).

    Start-up artifacts are allowed. The optional measured extension changes only
    the prefix-loss limit. One 160-sample drop and one or two whole source buffers
    of inserted zeros are independently reportable; any other drop, alteration or
    padding still fails. Each conjunct is returned by name so a red says which one
    failed.
    """
    if startup_extension_samples < 0:
        raise ValueError("startup_extension_samples must be non-negative")
    effective_window_samples = STARTUP_WINDOW_SAMPLES + startup_extension_samples
    parts = segments(run)
    ramp_parts = [
        part
        for part in parts
        if part["kind"] == "ramp" and part["source_index"] is not None
    ]
    a_parts = [part for part in ramp_parts if (part["source_index"] or 0) < a_samples]
    b_parts = [part for part in ramp_parts if (part["source_index"] or 0) >= b_offset]
    prefix_lost = a_parts[0]["source_index"] if a_parts else None
    bad_inserts: list[str] = []
    reported_inserts: list[str] = []
    dropped: list[str] = []
    reported_drops: list[str] = []

    def judge_inserts(owned: list[Segment]) -> None:
        for position, part in enumerate(parts):
            if part not in owned:
                continue
            following = parts[position + 1] if position + 1 < len(parts) else None
            after = parts[position + 2] if position + 2 < len(parts) else None
            if not (
                following is not None
                and following["kind"] == "zero"
                and after is not None
                and after in owned
            ):
                continue
            at = after["source_index"] or 0
            length = following["length"]
            expected_at = (part["source_index"] or 0) + part["length"]
            if at != expected_at:
                continue
            in_startup = at - (owned[0]["source_index"] or 0) <= STARTUP_WINDOW_SAMPLES
            if in_startup and owned is a_parts and length % SOURCE_BUFFER_SAMPLES == 0:
                continue
            if (
                length % SOURCE_BUFFER_SAMPLES == 0
                and length <= MAX_INSERT_BUFFERS * SOURCE_BUFFER_SAMPLES
            ):
                reported_inserts.append(f"{length}@{at}")
            else:
                bad_inserts.append(f"{length}@{at}")

    judge_inserts(a_parts)
    judge_inserts(b_parts)
    part_positions = {id(part): position for position, part in enumerate(parts)}
    expected_next = prefix_lost
    bad_drop_in_a = False
    for position, part in enumerate(a_parts):
        if part["source_index"] != expected_next:
            at = expected_next or 0
            actual = part["source_index"] or 0
            previous = a_parts[position - 1] if position else None
            directly_continues = previous is None or (
                part_positions[id(part)] == part_positions[id(previous)] + 1
            )
            after_startup = at - (prefix_lost or 0) > STARTUP_WINDOW_SAMPLES
            if (
                directly_continues
                and after_startup
                and actual - at == SOURCE_BUFFER_SAMPLES
                and len(reported_drops) < MAX_REPORTED_DROPS
            ):
                reported_drops.append(f"{SOURCE_BUFFER_SAMPLES}@{at}")
            else:
                dropped.append(f"{expected_next}->{part['source_index']}")
                bad_drop_in_a = True
        expected_next = (part["source_index"] or 0) + part["length"]
    b_next = b_offset
    b_exact = bool(b_parts)
    for position, part in enumerate(b_parts):
        if part["source_index"] != b_next:
            at = b_next
            actual = part["source_index"] or 0
            previous = b_parts[position - 1] if position else None
            directly_continues = previous is None or (
                part_positions[id(part)] == part_positions[id(previous)] + 1
            )
            if (
                directly_continues
                and actual - at == SOURCE_BUFFER_SAMPLES
                and len(reported_drops) < MAX_REPORTED_DROPS
            ):
                reported_drops.append(f"{SOURCE_BUFFER_SAMPLES}@{at}")
            else:
                b_exact = False
        b_next = (part["source_index"] or 0) + part["length"]
    b_exact = b_exact and b_next == b_offset + b_samples
    conjuncts = {
        "prefix_within_startup": prefix_lost is not None
        and prefix_lost <= effective_window_samples,
        "inserts_whole_buffers": not bad_inserts,
        "nothing_dropped_in_a": not bad_drop_in_a,
        "a_reaches_its_end": expected_next == a_samples,
        "b_exact_with_reported_inserts": b_exact,
    }
    return {
        "passed": all(conjuncts.values()),
        "conjuncts": conjuncts,
        "prefix_lost": prefix_lost,
        "bad_inserts": bad_inserts,
        "reported_inserts": reported_inserts,
        "reported_drops": reported_drops,
        "dropped": dropped,
        "base_window_samples": STARTUP_WINDOW_SAMPLES,
        "startup_extension_samples": startup_extension_samples,
        "window_samples": effective_window_samples,
    }


#: Exact samples checked after a candidate insert before it is accepted as one.
_RESUME_CHECK_SAMPLES = 32


class SourceLocation(TypedDict):
    location: int
    inserts: list[str]
    drops: list[str]
    mismatch: int | None


def locate_with_whole_buffer_inserts(
    captured: Sequence[int], source: Sequence[int]
) -> SourceLocation:
    """Find `source` in `captured` with ruled 10 ms inserts and one drop.

    Speech carries real zeros, so an insert is recognised where the capture
    holds zeros the source does not and the source resumes exactly one or two
    source buffers later; an insert inside silence is therefore reported where
    speech resumes. `location` is -1 and `mismatch` names the source index on
    failure. One exact 160-sample source skip is reported in `drops`.
    """
    anchor = next(
        (
            index
            for index in range(len(source) - _RESUME_CHECK_SAMPLES + 1)
            if any(source[index : index + _RESUME_CHECK_SAMPLES])
        ),
        None,
    )
    if anchor is None:
        return {"location": -1, "inserts": [], "drops": [], "mismatch": 0}
    window = list(source[anchor : anchor + _RESUME_CHECK_SAMPLES])
    start = next(
        (
            index
            for index in range(len(captured) - _RESUME_CHECK_SAMPLES + 1)
            if list(captured[index : index + _RESUME_CHECK_SAMPLES]) == window
        ),
        None,
    )
    if start is None or start < anchor or any(captured[start - anchor : start]):
        return {"location": -1, "inserts": [], "drops": [], "mismatch": anchor}
    location = start - anchor
    inserts: list[str] = []
    drops: list[str] = []
    i, j = start, anchor
    while j < len(source):
        if i < len(captured) and captured[i] == source[j]:
            i += 1
            j += 1
            continue
        for buffers in range(1, MAX_INSERT_BUFFERS + 1):
            length = buffers * SOURCE_BUFFER_SAMPLES
            resumed = i + length
            if (
                i < len(captured)
                and not any(captured[i:resumed])
                and list(captured[resumed : resumed + _RESUME_CHECK_SAMPLES])
                == list(source[j : j + _RESUME_CHECK_SAMPLES])
            ):
                inserts.append(f"{length}@{j}")
                i = resumed
                break
        else:
            resumed = j + SOURCE_BUFFER_SAMPLES
            if (
                len(drops) < MAX_REPORTED_DROPS
                and list(captured[i : i + _RESUME_CHECK_SAMPLES])
                == list(source[resumed : resumed + _RESUME_CHECK_SAMPLES])
                and len(source[resumed : resumed + _RESUME_CHECK_SAMPLES])
                == _RESUME_CHECK_SAMPLES
            ):
                drops.append(f"drop{SOURCE_BUFFER_SAMPLES}@{j}")
                j = resumed
                continue
            return {
                "location": -1,
                "inserts": inserts,
                "drops": drops,
                "mismatch": j,
            }
        continue
    return {"location": location, "inserts": inserts, "drops": drops, "mismatch": None}
