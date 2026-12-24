"""Validate the generated Grafana provisioning surface."""

from __future__ import annotations

import json
import re
from copy import deepcopy
from importlib import import_module
from pathlib import Path
from typing import Protocol, TextIO, cast

import pytest

from scripts.observability.gen_dashboards import DASHBOARDS
from therapy.observability.interactions import JsonValue, require_json_object
from therapy.observability.logging import (
    _ALLOWED_EVENT_FIELDS,  # pyright: ignore[reportPrivateUsage]
)
from therapy.observability.metrics import INSTRUMENTS, InstrumentKind

ROOT = Path(__file__).resolve().parents[3]
DASHBOARD_DIR = ROOT / "deploy/observability/dashboards"
ALERTS_PATH = (
    ROOT / "deploy/observability/grafana/provisioning/alerting/therapy-alerts.yaml"
)
RUNBOOK_DIR = ROOT / "deploy/observability/runbooks"
OWNED_SOURCE = "\n".join(
    path.read_text(encoding="utf-8")
    for path in sorted((ROOT / "src/therapy").rglob("*.py"))
)
EXTERNAL_PREFIXES = ("process_", "http_", "httpcheck_", "scrape_", "stun_", "turn_")
METRIC_RE = re.compile(
    r"\b(?:therapy|process|http|httpcheck|scrape|stun|turn)_[A-Za-z0-9_:]+\b|\bup\b"
)
METRIC_FAMILY_RE = re.compile(r'__name__=~"(?:therapy|stun|turn)_')


class _YamlModule(Protocol):
    def safe_load(self, stream: TextIO) -> object: ...


_yaml_module = import_module("yaml")
if not callable(getattr(_yaml_module, "safe_load", None)):
    raise RuntimeError("PyYAML safe_load is unavailable")
YAML = cast(_YamlModule, _yaml_module)


def _prometheus_instrument_names() -> set[str]:
    """Return names produced by the LGTM OTLP Prometheus translation."""
    names: set[str] = set()
    for spec in INSTRUMENTS:
        if spec.kind is InstrumentKind.HISTOGRAM:
            names.update(
                f"{spec.name}_{suffix}" for suffix in ("bucket", "sum", "count")
            )
        elif spec.kind is InstrumentKind.GAUGE and spec.name.endswith("_unixtime"):
            names.add(f"{spec.name}_seconds")
        elif spec.kind is InstrumentKind.GAUGE and spec.unit == "1":
            # The translation suffixes a dimensionless gauge, never a counter.
            names.add(f"{spec.name}_ratio")
        else:
            names.add(spec.name)
    return names


RULE_FILE_KEYS = {
    "uid",
    "title",
    "condition",
    "for",
    "keepFiringFor",
    "noDataState",
    "execErrState",
    "annotations",
    "labels",
    "data",
}
#: Exactly as LGTM stores them; a prefix would let a wrong suffix through.
STORED_EXTERNAL_METRICS = {
    "up",
    "process_start_time_seconds",
    "process_memory_usage_bytes",
}


def _assert_stored_metrics(expr: str, *, context: str) -> None:
    """Assert an alert reads names Prometheus really holds.

    The OTLP translation gives a gauge of unit "1" the suffix `_ratio`. Three
    rules read the bare names, matched nothing and never rang.
    """
    ratios = {
        spec.name
        for spec in INSTRUMENTS
        if spec.kind is InstrumentKind.GAUGE and spec.unit == "1"
    }
    stored = (
        (_prometheus_instrument_names() - ratios)
        | {f"{name}_ratio" for name in ratios}
        | STORED_EXTERNAL_METRICS
    )
    unknown = set(METRIC_RE.findall(expr)) - stored
    assert not unknown, f"{context} reads names never stored: {sorted(unknown)}"


def _assert_logql_reads_owned_events(expr: str, *, context: str) -> None:
    """Assert a log alert names events the server emits and fields it keeps."""
    names = re.findall(r'event_name=~?"([^"]+)"', expr)
    assert names, f"{context} names no event"
    for name in {part for group in names for part in group.split("|")}:
        assert f'"{name}"' in OWNED_SOURCE, f"{context}: nothing emits {name}"
    fields = set(re.findall(r'\|\s*(\w+)\s*(?:=~|!~|!=|=)\s*"', expr))
    unknown = fields - _ALLOWED_EVENT_FIELDS - {"event_name"}
    assert not unknown, f"{context} filters on fields no line carries: {unknown}"


def _assert_known_metrics(expr: str, *, context: str) -> None:
    """Assert all concrete metric tokens are manifest or approved external names."""
    names = set(METRIC_RE.findall(expr))
    assert names or METRIC_FAMILY_RE.search(expr), (
        f"{context} has no recognizable metric: {expr}"
    )
    known = _prometheus_instrument_names()
    unknown = {
        name
        for name in names
        if name != "up" and name not in known and not name.startswith(EXTERNAL_PREFIXES)
    }
    assert not unknown, f"{context} references unknown metrics: {sorted(unknown)}"


#: `therapy_x_total{label="value"` / `{label!="value"` — equality matchers only.
#: Regex matchers (`=~`) are deliberately skipped: they are how a query asks for
#: a family rather than a value, and holding one to a declared literal would ban
#: the thing it is for.
_LABEL_MATCHER_RE = re.compile(
    r"\b(therapy_[A-Za-z0-9_]+?)(?:_bucket|_sum|_count)?\s*\{([^}]*)\}"
)
_EQUALITY_RE = re.compile(r'(\w+)\s*(!?=)\s*"([^"]*)"')
#: Labels Prometheus or the OTLP translation adds, which no instrument declares.
_INFRASTRUCTURE_LABELS = frozenset(
    {"job", "instance", "le", "quantile", "service", "service_name", "__name__"}
)


def _assert_label_matchers_are_declared(expr: str, *, context: str) -> None:
    """Every `label="value"` names a dimension the instrument actually has.

    A panel that filters on a label the instrument does not declare, or on a
    value it can never emit, does not error anywhere. Prometheus returns an
    empty vector, Grafana draws an empty panel, and an alert on `> 0` never
    fires -- so the query reads as "this never happens" for as long as nobody
    checks. That is indistinguishable from health, which makes it the most
    expensive kind of wrong an alert can be, and it has already happened here:
    the routing-violation alert counted every scope in the process against a
    threshold meant for one, because nothing tied its matchers to the manifest.

    Cheap to state, and it only holds because every attribute in this manifest
    is closed-world. An instrument with a free-form label could not be checked
    this way at all.
    """
    index = {spec.name: spec for spec in INSTRUMENTS}
    for instrument, block in _LABEL_MATCHER_RE.findall(expr):
        spec = index.get(instrument)
        if spec is None:
            continue
        for label, operator, value in _EQUALITY_RE.findall(block):
            if label in _INFRASTRUCTURE_LABELS:
                continue
            declared = spec.attributes.get(label)
            assert declared is not None, (
                f"{context}: {instrument} has no label {label!r}, so this "
                f"matcher selects nothing. Declared: {sorted(spec.attributes)}."
            )
            # A negative matcher is a legitimate way to exclude a value, but
            # excluding one that cannot occur silently excludes nothing.
            assert value in declared, (
                f"{context}: {instrument}{{{label}{operator}{value!r}}} names a "
                f"value the instrument can never emit. Declared: {declared}."
            )


#: `sum(...) by (outcome, reason)` / `without (le)`.
_GROUPING_RE = re.compile(r"\b(by|without)\s*\(([^)]*)\)")
#: Any `therapy_x` token in metric position — followed by `{`, `(`, `[` or space.
_INSTRUMENT_TOKEN_RE = re.compile(
    r"\b(therapy_[A-Za-z0-9_]+?)(?:_bucket|_sum|_count)?[{(\[\s]"
)


def _assert_grouping_labels_are_declared(expr: str, *, context: str) -> None:
    """Every `by (...)` / `without (...)` label is a dimension something declares.

    The sibling of the matcher rule, and it fails differently rather than
    failing less. Grouping by a label no instrument carries does not select
    nothing -- it collapses every series into one, so the panel keeps drawing a
    line and the line is a sum over a dimension the reader believes is split.
    `by (provider)` on an instrument without `provider` reads as "all providers
    behave identically", which is the most convincing possible way to be wrong.

    Checked against the union of the labels declared by every instrument named
    in the expression, not per instrument, because a legitimate binary operation
    between two instruments may group by a label only one side declares.
    """
    index = {spec.name: spec for spec in INSTRUMENTS}
    instruments = [name for name in _INSTRUMENT_TOKEN_RE.findall(expr) if name in index]
    if not instruments:
        return
    declared: set[str] = set()
    for name in instruments:
        declared |= set(index[name].attributes)
    for keyword, group in _GROUPING_RE.findall(expr):
        for label in (item.strip() for item in group.split(",")):
            if not label or label in _INFRASTRUCTURE_LABELS or label in declared:
                continue
            raise AssertionError(
                f"{context}: {keyword} ({label}) groups by a label none of "
                f"{sorted(set(instruments))} declares, so every series collapses "
                f"into one instead of splitting. Declared: {sorted(declared)}."
            )


def _load_mapping(path: Path) -> dict[str, JsonValue]:
    """Load a JSON or YAML document and validate its object boundary."""
    with path.open(encoding="utf-8") as stream:
        payload: object = (
            json.load(stream) if path.suffix == ".json" else YAML.safe_load(stream)
        )
    return require_json_object(payload, str(path))


def _assert_dashboard_schema(dashboard: dict[str, JsonValue]) -> None:
    assert isinstance(dashboard.get("uid"), str)
    assert dashboard["uid"]
    assert isinstance(dashboard.get("title"), str)
    assert dashboard["title"]
    assert dashboard.get("schemaVersion") == 39
    panels = dashboard.get("panels")
    assert isinstance(panels, list)
    assert panels
    ids: set[int] = set()
    for item in panels:
        panel = require_json_object(item, "panel")
        panel_id = panel.get("id")
        assert isinstance(panel_id, int)
        assert not isinstance(panel_id, bool)
        assert panel_id > 0
        assert panel_id not in ids
        ids.add(panel_id)
        assert panel.get("type") in {"row", "stat", "timeseries"}
        grid = require_json_object(panel.get("gridPos"), "gridPos")
        for name in ("x", "y", "w", "h"):
            value = grid.get(name)
            assert isinstance(value, int)
            assert not isinstance(value, bool)
            assert value >= (1 if name in {"w", "h"} else 0)
        targets = panel.get("targets", [])
        assert isinstance(targets, list)
        refs: set[str] = set()
        for raw in targets:
            target = require_json_object(raw, "target")
            ref = target.get("refId")
            assert isinstance(ref, str)
            assert ref
            assert ref not in refs
            refs.add(ref)
            assert target.get("datasource") == {
                "type": "prometheus",
                "uid": "prometheus",
            }


def _assert_alert_schema(provisioning: dict[str, JsonValue]) -> None:
    assert provisioning.get("apiVersion") == 1
    groups = provisioning.get("groups")
    assert isinstance(groups, list)
    assert groups
    for raw_group in groups:
        group = require_json_object(raw_group, "group")
        assert isinstance(group.get("interval"), str)
        assert re.fullmatch(r"[1-9]\d*[smh]", str(group["interval"]))
        rules = group.get("rules")
        assert isinstance(rules, list)
        assert rules
        for raw_rule in rules:
            rule = require_json_object(raw_rule, "rule")
            # Grafana drops a key it does not know, such as `keep_firing_for`.
            assert set(rule) <= RULE_FILE_KEYS
            assert re.fullmatch(r"\d+[smh]", str(rule.get("for")))
            labels = require_json_object(rule.get("labels"), "labels")
            assert labels.get("severity") in {"warning", "critical"}
            data = rule.get("data")
            assert isinstance(data, list)
            assert data
            queries = [require_json_object(item, "query") for item in data]
            refs = [query.get("refId") for query in queries]
            assert all(isinstance(ref, str) and ref for ref in refs)
            assert len(set(str(ref) for ref in refs)) == len(refs)
            assert rule.get("condition") in refs
            for query in queries:
                model = require_json_object(query.get("model"), "model")
                assert model.get("refId") == query["refId"]
                if query.get("datasourceUid") == "__expr__":
                    if model.get("type") == "math":
                        used = set(re.findall(r"\$(\w+)", str(model["expression"])))
                        assert used
                        assert used <= {str(ref) for ref in refs} - {str(query["refId"])}
                        continue
                    assert model.get("type") == "threshold"
                    assert model.get("expression") in refs
                    assert model.get("expression") != query["refId"]
                    conditions = model.get("conditions")
                    assert isinstance(conditions, list)
                    assert conditions
                    for condition in conditions:
                        evaluator = require_json_object(
                            require_json_object(condition, "condition").get(
                                "evaluator"
                            ),
                            "evaluator",
                        )
                        assert evaluator.get("type") in {"gt", "lt"}
                        params = evaluator.get("params")
                        assert isinstance(params, list)
                        assert len(params) == 1
                        assert isinstance(params[0], int | float)
                        assert not isinstance(params[0], bool)
                else:
                    assert query.get("datasourceUid") in {"prometheus", "loki"}
                    window = require_json_object(
                        query.get("relativeTimeRange"), "window"
                    )
                    start, end = window.get("from"), window.get("to")
                    assert isinstance(start, int)
                    assert isinstance(end, int)
                    assert start > end >= 0


def test_dashboard_and_alert_structural_schema() -> None:
    paths = sorted(DASHBOARD_DIR.glob("*.json"))
    assert len(paths) == 6
    for path in paths:
        _assert_dashboard_schema(_load_mapping(path))
    _assert_alert_schema(_load_mapping(ALERTS_PATH))


def test_dashboard_generator_matches_provisioned_json() -> None:
    assert {path.stem for path in DASHBOARD_DIR.glob("*.json")} == set(DASHBOARDS)
    for name, dashboard in DASHBOARDS.items():
        assert _load_mapping(DASHBOARD_DIR / f"{name}.json") == dashboard


def test_alert_schema_rejects_a_dangling_condition() -> None:
    provisioning = deepcopy(_load_mapping(ALERTS_PATH))
    groups = provisioning["groups"]
    assert isinstance(groups, list)
    group = require_json_object(groups[0], "group")
    rules = group["rules"]
    assert isinstance(rules, list)
    rule = require_json_object(rules[0], "rule")
    rule["condition"] = "missing"
    group["rules"] = [rule]
    provisioning["groups"] = [group]
    with pytest.raises(AssertionError):
        _assert_alert_schema(provisioning)


def test_collector_scrubs_content_in_every_broad_pipeline() -> None:
    collector = _load_mapping(ROOT / "deploy/observability/collector.yaml")
    processors = require_json_object(collector["processors"], "processors")
    denylist = require_json_object(processors["attributes/broad_denylist"], "denylist")
    actions = denylist["actions"]
    assert isinstance(actions, list)
    deleted = {
        str(action.get("key"))
        for raw in actions
        if (action := require_json_object(raw, "action")).get("action") == "delete"
    }
    assert {
        "transcript",
        "request.transcript",
        "gen_ai.input.messages",
        "gen_ai.output.messages",
        "raw_audio",
        "audio.data",
        "audio.samples",
        "audio.base64",
        "api_key",
        "authorization",
        "cookie",
        "sdp",
        "ice_candidates",
    } <= deleted
    classification = _load_mapping(
        ROOT / "tests/data/observability/classification.json"
    )
    assert {
        key
        for key, plane in classification.items()
        if plane in ("restricted", "forbidden")
    } <= deleted
    service = require_json_object(collector["service"], "service")
    pipelines = require_json_object(service["pipelines"], "pipelines")
    for name in ("logs/broad", "traces/broad", "metrics/broad", "metrics/probes"):
        pipeline = require_json_object(pipelines[name], name)
        stages = pipeline["processors"]
        assert isinstance(stages, list)
        assert "attributes/broad_denylist" in stages


def test_collector_probes_health_and_ready_without_free_text() -> None:
    collector = _load_mapping(ROOT / "deploy/observability/collector.yaml")
    receivers = require_json_object(collector["receivers"], "receivers")
    probe = require_json_object(receivers["http_check/therapy"], "probe")
    targets = probe["targets"]
    assert isinstance(targets, list)
    assert {
        (str(target.get("endpoint")), str(target.get("method")))
        for raw in targets
        if (target := require_json_object(raw, "target"))
    } == {
        ("http://therapy:8000/health", "GET"),
        ("http://therapy:8000/ready", "GET"),
    }
    # httpcheck.error carries error.message, which is free text.
    metrics = require_json_object(probe["metrics"], "metrics")
    assert require_json_object(metrics["httpcheck.error"], "error")["enabled"] is False

    service = require_json_object(collector["service"], "service")
    pipelines = require_json_object(service["pipelines"], "pipelines")
    pipeline = require_json_object(pipelines["metrics/probes"], "metrics/probes")
    assert pipeline["receivers"] == ["http_check/therapy"]
    stages = pipeline["processors"]
    assert isinstance(stages, list)
    # The denylist deletes http.url; the probe's identity must be copied first.
    assert stages.index("attributes/probe_target") < stages.index("attributes/broad_denylist")
    processors = require_json_object(collector["processors"], "processors")
    keep = require_json_object(processors["attributes/probe_target"], "probe_target")
    assert keep["actions"] == [
        {"key": "probe.target", "from_attribute": "http.url", "action": "insert"}
    ]


@pytest.mark.parametrize(
    "expr",
    [
        "rate(therapy_typo_total[5m])",
        'sum(rate(therapy_client_events_total{outcome="made_up"}[5m]))',
        'sum(rate(therapy_client_events_total{undeclared="success"}[5m]))',
        "sum by (made_up) (rate(therapy_client_events_total[5m]))",
    ],
)
def test_metric_parity_rejects_invalid_queries(expr: str) -> None:
    with pytest.raises(AssertionError):
        _assert_query_parity(expr)


@pytest.mark.parametrize(
    "expr",
    ["therapy_ser_sidecar_ready", "process_memory_usage", "therapy_voice_pipeline_active"],
)
def test_an_alert_may_not_read_a_name_prometheus_never_stores(expr: str) -> None:
    with pytest.raises(AssertionError, match="never stored"):
        _assert_stored_metrics(expr, context="mutation")


@pytest.mark.parametrize(
    "expr",
    [
        '{service_name="therapy"} | event_name="voice.nobody_emits_this"',
        '{service_name="therapy"} | event_name="voice.reply_archived" | made_up="x"',
    ],
)
def test_a_log_alert_may_not_read_an_event_nobody_writes(expr: str) -> None:
    with pytest.raises(AssertionError):
        _assert_logql_reads_owned_events(expr, context="mutation")


def test_alert_schema_rejects_a_rule_key_grafana_drops() -> None:
    provisioning = deepcopy(_load_mapping(ALERTS_PATH))
    groups = provisioning["groups"]
    assert isinstance(groups, list)
    group = require_json_object(groups[0], "group")
    rules = group["rules"]
    assert isinstance(rules, list)
    rule = require_json_object(rules[0], "rule")
    rule["keep_firing_for"] = "30m"
    group["rules"] = [rule]
    provisioning["groups"] = [group]
    with pytest.raises(AssertionError):
        _assert_alert_schema(provisioning)


def _assert_query_parity(expr: str) -> None:
    _assert_known_metrics(expr, context="mutation")
    _assert_label_matchers_are_declared(expr, context="mutation")
    _assert_grouping_labels_are_declared(expr, context="mutation")


def test_dashboard_promql_uses_declared_or_external_metrics() -> None:
    dashboard_paths = sorted(DASHBOARD_DIR.glob("*.json"))
    assert len(dashboard_paths) == 6

    sli_panels = 0
    for path in dashboard_paths:
        dashboard = _load_mapping(path)
        templating = dashboard.get("templating")
        assert templating == {"list": []}, f"{path} must not expose variables"
        panels = dashboard.get("panels")
        assert isinstance(panels, list)
        for panel in panels:
            assert isinstance(panel, dict)
            title = panel.get("title")
            assert isinstance(title, str)
            if title.startswith("SLI:"):
                sli_panels += 1
                description = panel.get("description")
                assert isinstance(description, str)
                assert "Definition:" in description
                assert "Target:" in description
            targets = panel.get("targets", [])
            assert isinstance(targets, list)
            for target in targets:
                assert isinstance(target, dict)
                expr = target.get("expr")
                assert isinstance(expr, str)
                assert expr
                _assert_known_metrics(expr, context=f"{path.name}: {title}")
                _assert_label_matchers_are_declared(
                    expr, context=f"{path.name}: {title}"
                )
                _assert_grouping_labels_are_declared(
                    expr, context=f"{path.name}: {title}"
                )

    assert sli_panels >= 8


def test_alert_promql_and_runbook_provisioning() -> None:
    provisioning = _load_mapping(ALERTS_PATH)
    groups = provisioning.get("groups")
    assert isinstance(groups, list)
    assert groups

    alert_count = 0
    alert_uids: set[str] = set()
    for group in groups:
        assert isinstance(group, dict)
        rules = group.get("rules")
        assert isinstance(rules, list)
        assert rules
        group_runbooks: set[str] = set()
        for rule in rules:
            assert isinstance(rule, dict)
            uid = rule.get("uid")
            assert isinstance(uid, str)
            assert uid not in alert_uids
            alert_uids.add(uid)
            title = rule.get("title")
            assert isinstance(title, str)
            annotations = rule.get("annotations")
            assert isinstance(annotations, dict)
            runbook = annotations.get("runbook")
            assert isinstance(runbook, str)
            group_runbooks.add(runbook)
            runbook_path = ROOT / runbook
            assert runbook_path.parent == RUNBOOK_DIR
            assert runbook_path.is_file(), f"{title}: missing {runbook}"

            data = rule.get("data")
            assert isinstance(data, list)
            expressions = 0
            for query in data:
                assert isinstance(query, dict)
                if query.get("datasourceUid") == "__expr__":
                    continue
                model = query.get("model")
                assert isinstance(model, dict)
                assert model.get("instant") is True
                assert model.get("range") is False
                expr = model.get("expr")
                assert isinstance(expr, str)
                assert expr
                expressions += 1
                # One empty answer turns the whole rule into "no data". That ends an
                # alarm that is still true, and its text cannot be filled in.
                assert "$values" not in str(annotations["summary"]) or re.search(
                    r" or vector\(\d\)$", expr
                ), f"{title}: a query can come back empty"
                if query.get("datasourceUid") == "loki":
                    _assert_logql_reads_owned_events(expr, context=f"alert: {title}")
                    continue
                _assert_stored_metrics(expr, context=f"alert: {title}")
                _assert_label_matchers_are_declared(expr, context=f"alert: {title}")
                _assert_grouping_labels_are_declared(expr, context=f"alert: {title}")
            assert expressions > 0
            alert_count += 1
        assert len(group_runbooks) == 1

    assert alert_count >= 20
    assert {
        "phone-microphone-fails",
        "voice-message-not-delivered",
        "voice-message-unanswered",
        "reply-sound-not-saved",
        "check-in-without-notification",
    } <= alert_uids



def test_disabled_ser_is_quiet_and_sustained_unreadiness_warns() -> None:
    groups = _load_mapping(ALERTS_PATH)["groups"]
    assert isinstance(groups, list)
    resources = next(group for group in groups
                     if isinstance(group, dict) and group["name"] == "therapy-resources")
    rules = resources["rules"]
    assert isinstance(rules, list)
    alert = next(rule for rule in rules
                 if isinstance(rule, dict) and rule["uid"] == "ser-sidecar-not-ready")
    assert alert["labels"] == {"severity": "warning", "group": "resources"}
    assert alert["noDataState"] == "OK"
    assert alert["for"] == "5m"
    queries = alert["data"]
    assert isinstance(queries, list)
    by_ref = {str(q["refId"]): require_json_object(q.get("model"), "model")
              for q in queries if isinstance(q, dict)}
    expr = by_ref["A"]["expr"]
    assert isinstance(expr, str)
    assert expr.startswith("min(last_over_time(therapy_ser_sidecar_ready_ratio[30d])")
    # Always one sample: a server with no reading at all is quiet, not NoData.
    assert expr.endswith("or vector(1)")
    condition = by_ref[str(alert["condition"])]
    assert condition["expression"] == "A"
    assert condition["conditions"] == [{"evaluator": {"type": "lt", "params": [1]}}]


def test_ser_hop_queue_wait_alert_warns_above_100ms() -> None:
    groups = _load_mapping(ALERTS_PATH)["groups"]
    assert isinstance(groups, list)
    resources = next(group for group in groups
                     if isinstance(group, dict) and group["name"] == "therapy-resources")
    rules = resources["rules"]
    assert isinstance(rules, list)
    alert = next(rule for rule in rules
                 if isinstance(rule, dict) and rule["uid"] == "ser-hop-queue-wait-high")
    assert alert["labels"] == {"severity": "warning", "group": "resources"}
    assert alert["noDataState"] == "OK"
    assert alert["for"] == "5m"
    queries = alert["data"]
    assert isinstance(queries, list)
    by_ref = {str(q["refId"]): require_json_object(q.get("model"), "model")
              for q in queries if isinstance(q, dict)}
    assert by_ref["A"]["expr"] == (
        'histogram_quantile(0.95, sum(rate(therapy_executor_queue_wait_seconds_bucket{workload_class="ser_hop"}[5m])) by (le, kind))'
    )
    condition = by_ref[str(alert["condition"])]
    assert condition["expression"] == "A"
    assert condition["conditions"] == [{"evaluator": {"type": "gt", "params": [0.1]}}]
