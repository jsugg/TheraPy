"""What `record_metric` would actually do with an observation, as an assertion.

The manifest tests in `tests/suites/meta/test_metrics_manifest.py` parse
`src/therapy` with `ast` and check every label value a call site spells out as a
string literal. That is the whole of the static coverage, and it reaches about a
third of the label bindings in the tree. The rest are expressions —
`outcome=outcome`, `name=event.name`, `bucket=count_bucket(count)`,
`provider=dims["provider"]` — and no parser can know what they evaluate to.

Nothing else covered them either, and the gap is not theoretical. `record_metric`
fails closed: an undeclared value with no `"unknown"` bucket takes the *whole
observation* with it, silently, behind a successful call. Two instruments shipped
that way — `transport_state` was refused for a year on an undeclared name, and
three of the five transport outcomes were refused on undeclared values — and in
both cases the producing code was correct, the call returned, and the counter
simply never moved.

The test doubles made that invisible rather than catching it. `metric_recorder`
appended whatever it was handed, so a test could assert an observation the
manifest would have thrown away and stay green forever. This module closes that:
every metric flowing through a double is first checked against the same rules the
real recorder applies, so a dynamic label that production would drop fails the
test that produced it, at the call site that produced it.

Opt out with `@pytest.mark.raw_metrics` when the drop *is* the subject — the
manifest tests that prove fail-closed behaviour have to be able to feed it a bad
value on purpose.
"""

from __future__ import annotations


class UnrecordableObservation(AssertionError):
    """An observation that `record_metric` would discard or silently rewrite."""


def assert_observation_survives(name: str, attributes: dict[str, str] | None) -> None:
    """Fail unless this observation would reach the backend exactly as given.

    Mirrors `telemetry.record_metric`, deliberately including the case it
    handles most quietly. A value outside the declared tuple is *not* always
    dropped: when the tuple carries `"unknown"` the value is rewritten to
    `"unknown"` and recorded, which reads on a dashboard as a real measurement
    of an unidentified thing rather than as the bug it is. So a clamp fails here
    too, and passing `"unknown"` deliberately is the way to say you meant it.
    """
    from therapy.observability.metrics import INSTRUMENT_INDEX

    spec = INSTRUMENT_INDEX.get(name)
    if spec is None:
        raise UnrecordableObservation(
            f"{name!r} is not in the instrument manifest, so `record_metric` "
            "returns without recording anything. Declare it in "
            "`src/therapy/observability/metrics.py`."
        )

    supplied = attributes or {}
    undeclared = sorted(supplied.keys() - spec.attributes.keys())
    if undeclared:
        raise UnrecordableObservation(
            f"{name}: {undeclared} are not declared attributes of this "
            f"instrument, so they are stripped before export. Declared: "
            f"{sorted(spec.attributes)}."
        )

    for key, allowed in spec.attributes.items():
        if key not in supplied:
            raise UnrecordableObservation(
                f"{name}: declared attribute {key!r} was not supplied, and a "
                "missing dimension drops the whole observation rather than "
                "recording it without that label."
            )
        value = str(supplied[key])
        if value in allowed:
            continue
        if "unknown" in allowed:
            raise UnrecordableObservation(
                f"{name}: {key}={value!r} is not declared, so it is recorded as "
                f"{key}='unknown' — the series exists and says nothing. "
                f"Declared: {allowed}."
            )
        raise UnrecordableObservation(
            f"{name}: {key}={value!r} is not declared and this attribute has no "
            f"'unknown' bucket, so the whole observation is dropped and the "
            f"call still returns. Declared: {allowed}."
        )
