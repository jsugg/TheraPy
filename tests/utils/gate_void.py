"""Declare a run VOID, and certify on the worker that a declared void is one.

A void is a run whose stimulus or precondition never formed: it is evidence
neither way, so it is re-run (or its setup repaired), never read as red or green.

- `declare_void` is the one emitter. It writes a durable record, then fails the
  test with a `pytest.fail.Exception` carrying the declaration as `gate_void`.
  The message keeps the marker-headed text readers already grep. Ruling (1) of
  spec "2026-11-08 (VOID recognition)": the caller passes every gated conjunct it
  has already computed (`pending`), and names in `explains` the stimulus defect
  behind each false one. A false conjunct outside `explains` is an own-reason
  failure already observed, so the void is discarded and the test fails RED.
- `certify` decides from one node's phase outcomes whether its declaration
  stands (N1-N5). The exception counts, never message text: a red whose
  traceback quotes a marker is still a red.
- `session_exit` is the session table (ruling 3): any red leaves pytest's exit
  as it is; no red, at least one certified void and a VALID run exit
  `VOID_EXIT_STATUS`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal, Never, cast
from uuid import uuid4

import pytest

type VoidKind = Literal["stimulus", "precondition", "memory", "source"]
type VoidClass = Literal["rerun", "setup"]
type VoidScope = Literal["node", "shard", "lane"]
type Phase = Literal["setup", "call", "teardown"]
type MarkerCheck = Literal["checked", "unchecked"]

VOID_STIMULUS_MARKER: Final = "VOID_STIMULUS"
VOID_PRECONDITION_MARKER: Final = "VOID_PRECONDITION"
VOID_MEMORY_MARKER: Final = "VOID_MEMORY"
VOID_SOURCE_MARKER: Final = "VOID_SOURCE"
#: The failure's attribute carrying its declaration, and the JUnit property name.
GATE_VOID_ATTR: Final = "gate_void"
#: The run's exit when its only failures are certified voids (ruling 3).
VOID_EXIT_STATUS: Final = 98
SIGNAL_VERSION: Final = 1
#: Where a declaration that names no directory leaves its record.
VOID_RECORD_DIR: Final = Path(__file__).resolve().parents[2] / ".e2e-tmp" / "gate-void"

#: Spelled as the sweep readers spell it (`loaded_arm.py`), so both see the same markers.
_GATE_ASSERTION: Final = re.compile(r"GATE_ASSERTION\s+(\{.*\})")


@dataclass(frozen=True)
class KindRule:
    """What a kind of void asks of its readers: re-run, or repair the setup."""

    marker: str
    void_class: VoidClass
    scope: VoidScope


KIND_RULES: Final[Mapping[VoidKind, KindRule]] = MappingProxyType(
    {
        "stimulus": KindRule(VOID_STIMULUS_MARKER, "rerun", "node"),
        "precondition": KindRule(VOID_PRECONDITION_MARKER, "rerun", "node"),
        # H8 at the peak: swap was under every timing in the shard, not just this node.
        "memory": KindRule(VOID_MEMORY_MARKER, "setup", "shard"),
        # The server ran other source than the lane selected, as every server it starts will.
        "source": KindRule(VOID_SOURCE_MARKER, "setup", "lane"),
    }
)


@dataclass(frozen=True)
class VoidDeclaration:
    """One declared void, as its durable record states it."""

    kind: VoidKind
    reason: str
    evidence: Mapping[str, object]
    pending: Mapping[str, bool]
    explains: Mapping[str, str]
    node: str
    record: Path

    @property
    def rule(self) -> KindRule:
        return KIND_RULES[self.kind]

    def record_for(self, node: str) -> Path:
        """This void's record naming `node`.

        A fixture shared by several nodes declares once, in the setup of the
        first; pytest then fails each later node with the same failure. Each
        gets a record of its own, since a reader matches a record to its node.
        """
        if node == self.node:
            return self.record
        path = self.record.with_name(
            f"{self.record.stem}-{hashlib.sha256(node.encode()).hexdigest()[:12]}.json"
        )
        if not path.exists():
            shared = {**self.as_record(), "node": node, "declared_in": self.node}
            path.write_text(encode_json(shared), encoding="utf-8")
        return path

    def as_record(self) -> dict[str, object]:
        rule = self.rule
        return {
            "v": SIGNAL_VERSION,
            "kind": self.kind,
            "class": rule.void_class,
            "marker": rule.marker,
            "scope": rule.scope,
            "node": self.node,
            "reason": self.reason,
            "evidence": dict(self.evidence),
            "pending": dict(self.pending),
            "explains": dict(self.explains),
        }


def declare_void(
    kind: VoidKind,
    reason: str,
    evidence: Mapping[str, object],
    *,
    pending: Mapping[str, bool],
    explains: Mapping[str, str],
    node: str | None = None,
    record_dir: Path | None = None,
    message: str | None = None,
    pytrace: bool = False,
) -> Never:
    """Fail the current test as a void, or as a RED under ruling (1).

    Args:
        kind: What never formed; it decides the marker, class and scope.
        reason: The precondition or stimulus that did not hold, in words.
        evidence: The measured values behind `reason`.
        pending: Every gated conjunct already computed, by name.
        explains: For each false conjunct, the stimulus defect that made it false.
        node: The declaring node; the current test's when omitted.
        record_dir: Where the durable record is written; `VOID_RECORD_DIR` if None.
        message: The failure text, for a caller with a format of its own; it must
            be headed by the kind's marker. Default: `<marker> <reason>: <evidence>`.
        pytrace: Whether pytest shows a traceback beneath the message.

    Raises:
        AssertionError: A false conjunct is not in `explains`; no record is written.
        ValueError: The declaration is malformed; no record is written.
        pytest.fail.Exception: The void, after its record is durable.
    """
    __tracebackhide__ = True
    rule = KIND_RULES[kind]
    if not reason.strip():
        raise ValueError("a void needs a reason")
    held = {name: bool(value) for name, value in pending.items()}
    _check_explains(held, explains)
    unexplained = sorted(
        name for name, holds in held.items() if not holds and name not in explains
    )
    if unexplained:
        raise AssertionError(
            f"RED, not {rule.marker}: {reason}: gated conjuncts already false and "
            f"not explained by the stimulus: {json.dumps(unexplained)}; "
            f"pending={json.dumps(held, sort_keys=True)}"
        )
    headline = (
        f"{rule.marker} {reason}: {json.dumps(evidence, sort_keys=True, default=str)}"
        if message is None
        else message
    )
    if not headline.startswith(f"{rule.marker} "):
        raise ValueError(f"a {kind} void's message must be headed by {rule.marker!r}")
    declaration = VoidDeclaration(
        kind=kind,
        reason=reason,
        evidence=MappingProxyType(dict(evidence)),
        pending=MappingProxyType(held),
        explains=MappingProxyType(dict(explains)),
        node=_current_node() if node is None else node,
        record=(VOID_RECORD_DIR if record_dir is None else record_dir)
        / f"{uuid4().hex}.json",
    )
    declaration.record.parent.mkdir(parents=True, exist_ok=True)
    declaration.record.write_text(
        encode_json(declaration.as_record()), encoding="utf-8"
    )
    failure = pytest.fail.Exception(headline, pytrace=pytrace)
    setattr(failure, GATE_VOID_ATTR, declaration)
    raise failure


def declaration_of(error: BaseException) -> VoidDeclaration | None:
    """The void a failure declares; None for anything else, whatever its text."""
    if not isinstance(error, pytest.fail.Exception):
        return None
    declaration: object = getattr(error, GATE_VOID_ATTR, None)
    return declaration if isinstance(declaration, VoidDeclaration) else None


@dataclass(frozen=True)
class PhaseOutcome:
    """One phase's report, as the certifier needs it."""

    when: Phase
    failed: bool
    skipped: bool
    xfail: bool
    error: BaseException | None


@dataclass(frozen=True)
class Certification:
    """Whether a node's declared void stands; `refusal` says why it does not."""

    declaration: VoidDeclaration | None
    phase: Phase | None
    refusal: str | None
    markers: MarkerCheck
    claims_before: tuple[str, ...]

    @property
    def certified(self) -> bool:
        return self.declaration is not None and self.refusal is None

    def signal(self, node: str) -> dict[str, object]:
        """The one-line signal a certified void reports, keyed as readers expect."""
        if self.declaration is None or self.refusal is not None:
            raise ValueError("only a certified void has a signal")
        rule = self.declaration.rule
        return {
            "v": SIGNAL_VERSION,
            "class": rule.void_class,
            "claims_before": list(self.claims_before),
            "evidence": dict(self.declaration.evidence),
            "kind": self.declaration.kind,
            "marker": rule.marker,
            "markers": self.markers,
            "node": node,
            "phase": self.phase,
            "reason": self.declaration.reason,
            "record": str(self.declaration.record_for(node)),
            "scope": rule.scope,
        }


def certify(outcomes: Sequence[PhaseOutcome], stdout: str | None) -> Certification:
    """Decide whether one node's declared void stands (N1-N5).

    Args:
        outcomes: The node's phase outcomes, teardown included.
        stdout: Its captured stdout, or None when capture was off; N4 is then
            left to the reader, which holds the whole output.

    Returns:
        No declaration when no failed phase carries one; otherwise the
        declaration and, when it does not stand, the first criterion it broke.
    """
    markers: MarkerCheck = "unchecked" if stdout is None else "checked"
    failed = [outcome for outcome in outcomes if outcome.failed]
    declared = [
        (outcome, outcome.error, declaration)
        for outcome in failed
        if outcome.error is not None
        and (declaration := declaration_of(outcome.error)) is not None
    ]
    if not declared:
        return Certification(None, None, None, markers, ())
    outcome, error, declaration = declared[0]

    def refuse(reason: str) -> Certification:
        return Certification(declaration, outcome.when, reason, markers, ())

    if len(failed) != 1:
        phases = ", ".join(phase.when for phase in failed)
        return refuse(f"N1: {len(failed)} phases failed ({phases}), a void needs one")
    in_flight = error.__cause__ or error.__context__
    if in_flight is not None:
        return refuse(f"N2: declared while {type(in_flight).__name__} was in flight")
    if outcome.when == "teardown" or not any(
        phase.when == "teardown" for phase in outcomes
    ):
        return refuse("N3: teardown did not pass")
    claims: list[str] = []
    for line in (stdout or "").splitlines():
        if (found := _GATE_ASSERTION.search(line)) is None:
            continue
        marker = _read_marker(found.group(1))
        if marker is None:
            return refuse(f"N4: unreadable GATE_ASSERTION {found.group(1)[:200]}")
        if marker.get("evaluated") is not True:
            continue
        if marker.get("passed") is not True:
            return refuse(f"N4: {_claim(marker)} was evaluated and failed")
        claims.append(_claim(marker))
    if any(phase.skipped or phase.xfail for phase in outcomes):
        return refuse("N5: a skipped or xfail node is never a void")
    return Certification(declaration, outcome.when, None, markers, tuple(claims))


def session_exit(
    exitstatus: int, *, verdict: str, voids: int, reds: int, failures: int
) -> int:
    """The session's exit under ruling (3).

    Args:
        exitstatus: pytest's own exit.
        verdict: The run-validity verdict; only VALID can become a void.
        voids: Certified voids.
        reds: Failed or errored nodes that are not certified voids.
        failures: Failed reports pytest counted; each void accounts for exactly
            one (N1), so any surplus is a red nothing else attributed.
    """
    if (
        exitstatus == pytest.ExitCode.TESTS_FAILED
        and verdict == "VALID"
        and voids >= 1
        and reds == 0
        and failures == voids
    ):
        return VOID_EXIT_STATUS
    return exitstatus


def _check_explains(held: Mapping[str, bool], explains: Mapping[str, str]) -> None:
    unknown = sorted(set(explains) - set(held))
    if unknown:
        raise ValueError(f"explains names conjuncts not in pending: {unknown}")
    blank = sorted(name for name, why in explains.items() if not why.strip())
    if blank:
        raise ValueError(f"empty explanation for {blank}")


def _current_node() -> str:
    current = os.environ.get("PYTEST_CURRENT_TEST")
    if not current:
        raise ValueError("a void is declared only from inside a running test")
    return current.rsplit(" (", 1)[0]


def _read_marker(body: str) -> dict[str, object] | None:
    try:
        decoded: object = json.loads(body)
    except ValueError:
        return None
    if not isinstance(decoded, dict):
        return None
    return {
        str(key): value for key, value in cast("dict[object, object]", decoded).items()
    }


def _claim(marker: Mapping[str, object]) -> str:
    ac = marker.get("ac", marker.get("id"))
    claim = marker.get("claim")
    return f"{ac}: {claim}" if claim is not None else str(ac)


def encode_json(value: Mapping[str, object]) -> str:
    """Compact, key-sorted JSON; what the record, the property and the line carry."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
