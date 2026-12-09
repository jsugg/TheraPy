# TheraPy — Testing Architecture Audit

**Scope:** the testing system as a system — directory organization, suite boundaries, lane
definitions, fixtures, shared utilities, helper scripts, Docker/Compose integration, Makefile,
pytest configuration, Playwright, topology harness, observability tooling, CI posture, developer
workflow, documentation, naming, and ownership.

**Explicitly out of scope:** product correctness. The code under test is assumed functional.

**Measured baseline (at audit time)**

| Lane | Files | Test fns | Lines | Share of tests |
| --- | ---: | ---: | ---: | ---: |
| `unit` | 23 | 199 | 4,924 | 18% |
| `integration` | 75 | 572 | 26,756 | 52% |
| `dom` | 48 | 250 | 12,112 | 23% |
| `e2e` | 17 | 68 | 11,448 | 6% |
| `topology` | 11 | 10 | 4,044 | 1% |
| **Total** | **174** | **1,099** | **59,284** | |

Supporting infrastructure: `tests/conftest.py` (381), `tests/suites/dom/conftest.py` (832),
`tests/suites/e2e/conftest.py` (1,004), `tests/utils/` (371), `tests/fixtures/` (277),
`tests/scripts/` (3,935), plus `scripts/observability/` which the unit lane imports directly.

---

## 1. Strengths

These are not politeness. They are decisions I would keep in a redesign, and several of them are
better than what most teams at this scale ever build.

### 1.1 Failure attribution is treated as a first-class design goal

This is the single most impressive property of the system. Four autouse guards in
`tests/conftest.py` — `otel_isolation`, `telemetry_isolation`, `broad_log_isolation`, and
`_every_observation_survives_the_manifest` in `tests/fixtures/metrics.py` — all exist to convert
*action at a distance* into *a failure on the test that caused it*.

The OTel global provider is write-once; a test that hijacks it silently blinds every later
exporter. A leaked `propagate = False` silently empties every later log assertion. A leaked
telemetry provider cancels the next `TestClient` lifespan — one leak cost 178 setup errors across
files that all passed in isolation. Each guard restores state *and then asserts*, so the culprit
fails, not the victim.

Most codebases discover these problems, fix the symptom, and move on. This one turned each
incident into a permanent structural guard. That is Distinguished-level test engineering.

### 1.2 The metric manifest contract

`tests/utils/manifest_contract.py` closes a genuinely subtle hole: `record_metric` fails *closed*,
so an undeclared label value silently discards the whole observation behind a successful call. The
test doubles previously accepted anything, so a test could assert on an observation production
would have thrown away and stay green forever — and two instruments shipped that way.

Making the *autouse* validator apply to every test (not just the metrics-aware ones) is exactly
right, and the reasoning in the docstring — "the tests that spy on metrics are not the ones most
likely to emit an undeclared label" — is the correct inversion. The `raw_metrics` opt-out marker
for tests where the drop *is* the subject is the right escape hatch.

### 1.3 Executable architecture boundaries

`tests/suites/unit/test_architecture.py` enforces, via AST, that Pipecat imports are confined to
`integrations/pipecat`, that domain packages never import infrastructure, and that domain code
never touches FastAPI/Starlette/OTel or any observability backend SDK. This is the abstraction most
projects wish they had added five years earlier. It scales for free and it fails loudly.

`test_future_boundaries.py` extends this to launcher ordering (observability wired *before*
uvicorn), which is the kind of temporal contract that is otherwise untestable.

### 1.4 Test intent is documented at the point of use

The prose in `tests/suites/e2e/test_voice_happy_path.py`, `tests/suites/dom/conftest.py`, and
`tests/scripts/run_e2e_shards.py` explains *why the test exists*, *what it deliberately does not
cover*, and *what evidence motivated the design*. Named budget constants
(`CONNECT_BUDGET_MS`, `RECEIPT_BUDGET_MS`, `ANSWER_BUDGET_MS`) express product intent — "what the
owner is willing to stare at" — rather than arbitrary timeouts. A new engineer reading one of these
files learns the domain, not just the assertion.

Several decisions are documented *with measurements*: the host/container browser split cites 8
renderer crashes in 101 container runs against 0 in 101 host runs; the Chromium shard bound cites
34 clean launches; the topology cutoff table records a calibration sweep with dates. Evidence-backed
constants are rare and valuable.

### 1.5 The DOM lane is the right idea, correctly argued

Introducing a lane that runs *one client module in a blank page* — real DOM, real event semantics,
no server, no navigation, milliseconds per test — is the correct answer to "our only client
coverage is the slowest lane we have." The rejection of Node/vitest/jsdom is argued on real grounds
(second toolchain, second lockfile, second audit surface, and jsdom approximates worst exactly the
event/rendering behaviour the findings are about) rather than taste. Making it opt-*out* rather than
opt-in — "a lane that has to be asked for is a lane the client findings quietly do without" — is
the right default.

### 1.6 Isolation invariants are centralized and non-negotiable

`data_dir` redirects `THERAPY_DATA_DIR` at a throwaway temp dir for every test; `client` resets the
app's `lru_cache` singletons before *and* after. The E2E lane goes further and stands up a fully
isolated server with its own data directory. Given that this is a therapy application handling the
owner's real recordings, "no test ever touches real `/data`" is a safety property, not a
convenience, and it is enforced structurally rather than by convention.

The `_shared_embedding_weights` carve-out is a good example of principled exception handling:
immutable, pinned, carries nobody's data, shared deliberately, with an env override that restores
full isolation.

### 1.7 Topology lane concept

Two isolated bridge networks, coturn as the only dual-homed service, SDP exchanged through a named
volume that cannot route IP, reserved subnets so an overlap fails startup rather than weakening
isolation, and a `topology_selfcheck` role whose failure explicitly *voids* the other results. That
last idea — a marker that says "if this reds, every other result in this lane is meaningless" — is
excellent and I have rarely seen it made explicit.

### 1.8 `verify-lanes` as a rot detector

Collection-only, executes nothing, drives the Make targets rather than re-deriving lane commands,
records a JSON manifest, and diffs against the previous run. Built in direct response to the DOM
lane rotting for a week. The instinct — *measure what each lane contains, not just whether it
passes* — is correct and underused industry-wide.

### 1.9 Sharding with a stated isolation/throughput trade-off

`run_e2e_shards.py` routes nodes by *parameterisation* rather than by name (so a `[firefox]` variant
of a Chromium-listed test cannot land in both lanes), guarantees every node runs exactly once,
restarts the runtime between shards, and documents that raising the shard size buys wall-clock at
the cost of isolation. `--keep-going` for diagnosis versus fail-fast for gating is the right pair of
modes.

---

## 2. Findings

Severity scale: **Critical** (a gate is lying right now) · **High** (will bite within weeks, or
already bites daily) · **Medium** (compounding debt) · **Low** (polish / consistency).

---

### F-01 — The topology lane cannot execute. It has been dead since the `suites/` reorganisation.

**Severity: Critical**

`tests/suites/topology/topology_project.py:15-16`:

```python
REPO_ROOT = Path(__file__).resolve().parents[2]          # → <root>/tests
COMPOSE_FILE = REPO_ROOT / "tests" / "topology" / "compose.yaml"
```

Two compounding errors. From `tests/suites/topology/topology_project.py`, `parents[2]` is `tests/`,
not the repository root (that is `parents[3]`). And the literal path `tests/topology/compose.yaml`
predates the move into `tests/suites/`. The constant resolves to
`<root>/tests/tests/topology/compose.yaml`, which does not exist. The real file is at
`tests/suites/topology/compose.yaml`.

**Impact.** `make test-topology` runs `docker compose -f <nonexistent> up`, which fails, and the
session fixture calls `pytest.fail(...)`. Ten tests and 4,044 lines of hand-built network-isolation
infrastructure — arguably the highest-value, hardest-to-rebuild asset in the repo — are
unexecutable. The `topology_selfcheck` role that is supposed to void the lane's other results
cannot itself run.

**Why nobody noticed.** `verify_lanes.py` is collection-only by design, and the broken constant is
only *dereferenced* at fixture time. Collection succeeds, a non-zero count is recorded, and the lane
is reported healthy. The one tool built to detect lane rot is structurally blind to this failure
class. The topology lane is also excluded from `make check`, `addopts` filters it out by default,
and it is the only lane with no container-side entry point — so nothing in the daily loop touches
it.

**Root cause.** Path resolution is duplicated as ad-hoc `parents[N]` arithmetic in 24 places across
`tests/`. Directory depth is encoded as a magic integer at each site, so any reorganisation silently
breaks a subset. There is no single anchored `REPO_ROOT`.

**Long-term risk.** Every future move of a test file is a coin flip. More importantly: a lane can be
100% dead while every dashboard says it is fine.

**Recommendation.**
1. Fix the constant now.
2. Introduce `tests/support/paths.py` exporting one `REPO_ROOT` anchored on a sentinel file, and
   ban `parents[` in `tests/` with a meta-test (`test_architecture.py` already has the AST
   machinery).
3. Add a lane *liveness* check to `verify_lanes.py`: each lane must be able to execute at least one
   designated smoke node, not merely collect. Collection-only is necessary but demonstrably
   insufficient.

---

### F-02 — There is no CI. The entire quality gate is a local git hook.

**Severity: Critical**

There is no `.github/`, no `.gitlab-ci.yml`, no pipeline definition of any kind. The gate is
`.githooks/pre-push`, which requires the developer's Docker daemon to be running, is installed
manually via `make hooks`, and is bypassable with `git push --no-verify`.

**Impact.**
- Verification is neither reproducible nor observable. There is no record of what ran, on what
  commit, in what environment.
- The single-machine assumption is baked in everywhere: `make test-e2e` uses the host venv;
  `pre-push` refuses unless a container named `therapy` is running; the E2E lane shells out to
  `docker compose exec` from inside pytest fixtures; `.e2e-tmp` is a host bind mount.
- The e2e, topology, and t1/t2 push lanes run only when a human remembers.
- The prompt asks whether this scales "over years of development." Without CI, the answer is no at
  the first additional contributor.

**Root cause.** The system was built for a single-developer, single-machine workflow, and the
container/host split was optimised for that machine's characteristics rather than expressed as a
capability the environment either has or does not.

**Long-term risk.** The moment a second contributor exists, the gate is unenforceable. The moment
the machine changes, the calibrated constants (shard sizes, CPU pinning, renderer crash rates)
become unfounded.

**Recommendation.** Introduce CI with a job matrix that mirrors the lanes, and reduce the hooks to a
thin local convenience that shells the same targets. See §3.6 for the proposed shape. This is the
single highest-leverage change in the report; several other findings become tractable only once it
exists.

---

### F-03 — Stale path constants in the E2E conftest; one is live and misdirects a browser profile.

**Severity: High**

Historical source at `55eb5184`, `tests/suites/e2e/conftest.py:58-60`:

```python
REPO = Path(__file__).resolve().parents[1]          # → <root>/tests/suites
DATA = REPO / "tests" / "data"                      # → tests/suites/tests/data — does not exist
PROFILE = REPO / ".local" / "e2e-profile"           # → tests/suites/.local/e2e-profile
```

At this path, `parents[1]` resolves to `tests/suites`; the repository root is `parents[3]`.
Commit `14240ce1` moved the file from `tests/e2e/` to `tests/suites/e2e/`; commit `68be4e0e`
introduced the incorrect `parents[1]` expression after that move. At `55eb5184`, `_SCRATCH_ROOT`
on line 84 uses the correct `parents[3]`, 26 lines below the incorrect expression.

At that revision, `DATA` is dead. `PROFILE` is **live**: `voice_ctx`
(`tests/suites/e2e/conftest.py:881-899`) creates a persistent Chrome profile
there for the T1 push lane. It writes a browser profile into the test source tree, at a path whose
comment ("never committed") is true only by accident of a broad `.local/` gitignore rule.

**Recommendation.** Fold into the `tests/support/paths.py` change from F-01. Delete `DATA` and
`REPO`. Move the profile under `.e2e-tmp/` with the rest of the run scratch.

---

### F-04 — `.e2e-tmp` has grown to 7.9 GB across 94 orphaned directories. Nothing reclaims it.

**Severity: High**

At `55eb5184`, `_scratch_dir()` (`tests/suites/e2e/conftest.py:126-129`) calls
`tempfile.mkdtemp` under `.e2e-tmp/` without removing the directory. At `156d3bef`, the same helper
starts at `tests/suites/e2e/conftest.py:185`. Directories named `real-voice-*`, `journey-*`,
`e2e-data-*`, `ac3-*` have accumulated from at least 2026-08-01. `verify_lanes.py` also writes its manifests into the same tree
(`.e2e-tmp/lane-counts/`), and `loaded_arm.py` writes there too.

**Impact.** Disk exhaustion on the development machine; on the Docker VM this is doubly serious
because the compose file already documents that VM memory exhaustion wedges the hypervisor and takes
the Docker CLI and every port-forward down with it (observed twice). Diagnostic artifacts from
useful runs are indistinguishable from 90 stale ones. Nothing tells you which directory belongs to
which run.

**Root cause.** Fixtures own creation but not deletion, and no session-scoped or external sweeper
exists. The directories are *deliberately* kept after a run so failures can be diagnosed — a
correct instinct with no expiry policy attached to it.

**Recommendation.**
1. A session-scoped autouse fixture that prunes `.e2e-tmp/*` older than N hours at session start
   (start, not end, so the last run's artifacts survive for diagnosis).
2. Separate durable outputs (`lane-counts/`, experiment manifests) from disposable run scratch into
   two roots with different policies.
3. `make clean-scratch`, plus a guard that warns above a size threshold.
4. Name directories `<lane>-<git-sha>-<timestamp>-<pid>` so a directory is traceable to a run.

---

### F-05 — Zero test parallelisation. 1,099 tests run in one process.

**Severity: High**

`pytest-xdist` is absent from the dependency groups. `addopts` carries no `-n`. The only concurrency
in the system is `run_e2e_shards.py`, which is *serial* sharding for isolation, not parallelism —
and it adds a full container restart plus health wait between every shard.

**Impact.** The 572-test integration suite and the 250-test DOM lane are the developer's inner loop
and both are strictly serial. `make check` runs the full suite plus coverage in one process. The
feedback loop cost is the dominant tax on every change, and it grows linearly and forever.

**Root cause.** Several design choices are load-bearing against parallelism and were made without
that trade-off being named:
- One process-wide OTel provider and one in-memory exporter (`tests/utils/otel.py`).
- Module-level singleton resets via `lru_cache.cache_clear()`.
- `signal.SIGALRM`-based deadlines that only work on the main thread.
- A fixed 21-port range shared across the process, with in-process bookkeeping (`_taken_ports`).
- A single shared `real_voice_server` session fixture.

**Long-term risk.** This is the finding that most directly answers "what happens when the repo
triples in size": a 30-minute serial suite becomes 90 minutes, and the team stops running it.

**Recommendation.** Adopt `pytest-xdist` with `--dist loadfile` for `unit` and `integration` first
(loadfile preserves module-level fixture reuse and sidesteps most ordering hazards). This requires:
per-worker OTel exporters keyed on `PYTEST_XDIST_WORKER`; a port broker that partitions the range by
worker; and replacing SIGALRM deadlines with a thread-based watchdog (F-15). Treat DOM as the second
candidate (it is nearly embarrassingly parallel — one browser per module already). Leave `e2e` and
`topology` serial by design and say so explicitly.

---

### F-06 — `AppHarness` — a 456-line page object — lives inside `conftest.py` and is imported by 47 test modules.

**Severity: High**

`tests/suites/dom/conftest.py:241` defines `AppHarness` with 40+ methods. Forty-seven test files do
`from tests.suites.dom.conftest import AppHarness`.

**Impact.** `conftest.py` is a pytest-owned collection hook file, not a library module. Importing
from it couples every DOM test to pytest's conftest loading semantics (rootdir resolution, import
mode, plugin ordering). It is fragile under `importmode=importlib`, under rootdir changes, and under
any tool that loads conftests differently. It also means the DOM lane's single most important
abstraction has no module of its own, no independent test coverage, and no discoverable name —
a new engineer looking for "the DOM harness" finds a config file.

The same pattern appears in the topology lane (`test_turn_edge.py` imports from
`test_one_sided_turn.py` — a *test module* importing a *test module*) and historically in the E2E lane.
At `55eb5184`, `tests/suites/e2e/test_voice_real_pipeline.py:32` imports `SPOKEN_SENTENCE`
from the E2E conftest. At `156d3bef`, `tests/suites/e2e/test_voice_real_pipeline.py:36` imports
it from `tests.suites.e2e.spoken` instead.

**Root cause.** No designated home for importable test code. `tests/utils/` exists (4 small modules)
but the convention was never extended, so large shared abstractions accreted into whichever
`conftest.py` was nearest.

**Recommendation.** Establish `tests/support/` as a proper package (§3.2). Move `AppHarness` to
`tests/support/client/harness.py`, `DEFAULT_API` to `tests/support/client/api_defaults.py`, the
isolated-server machinery to `tests/support/servers/`, `SPOKEN_SENTENCE` to
`tests/support/fixtures/audio.py`. `conftest.py` files shrink to fixture wiring only. Enforce with a
meta-test forbidding `from tests.suites.*.conftest import` and `from tests.suites.*.test_*`.

---

### F-07 — Ten near-identical browser fixtures, each launching a fresh browser process per test.

**Severity: High**

At `55eb5184`, `tests/suites/e2e/conftest.py` defines `speaking_page`, `full_user_journey_page`,
`touch_page`,
`installability_page`, `connection_robustness_page`, `webrtc_page`, `trace_correlation_page`,
`service_worker_page`, `voice_page`, and `telemetry_page`. Roughly 200 lines that differ only in a
handful of flags: fake-mic on/off, `channel="chromium"` or not, `service_workers="block"` or not,
mobile viewport or not, permissions list. The historical definitions are at lines 221-383,
905-909, and 967-996. At `156d3bef`, `voice_page` is defined in
`tests/suites/e2e/browser_fixtures.py:617-620` and imported by the conftest.

**Impact.**
- Adding a new browser capability means writing an eleventh copy-paste fixture, and choosing between
  ten similar names is real cognitive load with no rule to guide it.
- A cross-cutting change (a new Chromium flag, a Playwright upgrade) must be applied ten times, and
  `--disable-dev-shm-usage` is already inconsistently present — `trace_correlation_page` omits it
  while every sibling documents it as the classic in-container renderer-crash cause.
- Each is function-scoped and launches a **whole browser process per test**. The DOM lane already
  solved this correctly (`dom_browser` is module-scoped: "pages are cheap; browsers are not"). The
  E2E lane, where launches are most expensive, did not.

**Root cause.** A missing abstraction. Browser capability is *data* (a set of independent flags),
but it is expressed as a *name-per-combination*, which is combinatorially doomed.

**Recommendation.** One declarative spec:

```python
@dataclass(frozen=True)
class BrowserSpec:
    engine: Literal["chromium", "firefox", "chrome"] = "chromium"
    microphone: Literal["none", "beep", "spoken"] = "none"
    service_workers: Literal["allow", "block"] = "allow"
    form_factor: Literal["phone", "desktop"] = "phone"
    permissions: frozenset[str] = frozenset()
```

One `page` fixture resolving the spec from a marker (`@pytest.mark.browser(microphone="spoken")`),
one browser cache keyed on the launch-relevant subset of the spec so identical specs share a
process, contexts created per test for isolation. Ten fixtures collapse to one factory, an eleventh
capability costs one field, and launch cost drops substantially.

---

### F-08 — Performance-experiment machinery is embedded in the correctness lane's conftest.

**Severity: High**

At `55eb5184`, `tests/suites/e2e/conftest.py:386-655` implements CPU pinning, `/proc`
inspection, cgroup reading, runqueue-wait accounting, and evidence serialisation for the
"loaded arm" experiments. At `156d3bef`, CPU pinning is in
`tests/utils/isolated_server.py:384-416`, rather than in that conftest range. The historical
implementation runs `docker compose exec` with an inline 60-line Python script embedded as a string
literal, and asserts on scheduler statistics.

**Impact.** Every E2E test pays the import and branch cost of experiment infrastructure it does not
use. The behaviour is env-var-triggered (`THERAPY_E2E_RESOURCE_ARM`, `THERAPY_E2E_SERVER_CPUS`,
`THERAPY_E2E_MIN_RUNQUEUE_WAIT_NS`) with cross-variable assertions scattered through the server
startup path, so `_serve_isolated` — the function every E2E test depends on — now has three
concerns: start a server, wait for it, and conduct a resource experiment. The inline Python-in-a-
string is unlintable, untypecheckable, and untestable.

**Root cause.** Boundary error: *measurement* and *verification* are different activities with
different determinism requirements, different failure semantics, and different audiences. They were
merged because both need an isolated server.

**Long-term risk.** Every future experiment (memory pressure, network shaping, cold-start) will
follow the precedent and land in the same file. `tests/suites/e2e/conftest.py` had 996 lines
at `55eb5184`; it has 982 lines at `156d3bef`, after the experiment code moved out.

**Recommendation.** Extract to `tests/experiments/` with its own runner and its own conftest,
sharing the *server* abstraction from `tests/support/servers/` but nothing else. Correctness lanes
should not be able to see the experiment knobs at all. Move the inline inspector to a real file
under `tests/support/probes/` so it is linted and type-checked like everything else.

---

### F-09 — The pyramid is inverted, and the `unit` lane is mostly meta-tests.

**Severity: High**

Integration is 52% of tests and 45% of test code; unit is 18%. Worse, inspecting the unit lane's
contents: `test_architecture.py`, `test_e2e_shards.py`, `test_loaded_arm.py`,
`test_metrics_manifest.py`, `test_observability_{config,fixtures,internals,model,routing,schema}.py`,
and `test_evaluation_{harness,judge}.py` are tests *about the repository and its tooling*, not about
the product domain. Actual domain unit tests amount to roughly `test_dialogue_transitions.py`,
`test_language*.py`, `test_modality.py`, `test_persona_voice.py`, `test_policy*.py`,
`test_proactive.py`, `test_protocol.py` — under 900 lines total for a voice assistant with dialogue,
memory, knowledge, perception, session, and speech subsystems.

**Impact.** The lane that should give sub-second feedback on domain logic barely covers domain
logic. Behaviour that is inherently a state machine — turn hold/release, endpointing, redelivery,
language switching, housekeeping deferral — is verified through `integration` (app + HTTP + DB) or
`dom` (browser), at 100–1000× the cost per assertion and with correspondingly worse failure
localisation. Several integration test names are pure state-machine statements:
`test_a_turn_is_not_held_open_by_someone_elses_recording`,
`test_the_housekeeping_waits_while_i_am_still_connecting`,
`test_a_held_turn_that_decoded_to_nothing_is_still_ended`.

**Root cause.** The domain logic is probably not *extractable* as pure functions today — it lives
inside FastAPI handlers and Pipecat processors. The test shape is a symptom of the production shape.
That is a fair reason, but it is an accumulating one.

**Long-term risk.** As the repo triples, the integration lane triples with it, and the serial suite
time becomes the binding constraint on development speed (compounding with F-05).

**Recommendation.** This is a product-architecture change with a testing payoff, and it should be
incremental: for each new turn/session behaviour, extract the decision into a pure function or
state machine in `src/therapy/session/` or `src/therapy/dialogue/`, unit-test it exhaustively
(including with property-based tests, §3.5), and let the integration test verify *wiring* only —
that the pure decision is consulted and its verdict honoured. Retrofit the three or four
highest-traffic areas (turn state, endpointing, housekeeping deferral). Also: move the meta-tests
into a `meta` lane so the `unit` count means what it says.

---

### F-10 — 25 silent `importorskip("pipecat")` calls make a host run a structurally false green.

**Severity: High**

The five heaviest Pipecat suites vanish on any host that cannot install the voice stack — which
includes macOS x86_64, where `pyproject.toml` deliberately excludes the dependency by marker.
`make test-fast` therefore reports success while skipping the least-covered, highest-risk code.

The `pre-push` hook documents this and refuses to run without the container. That is a good
mitigation, but it is prose in a bypassable hook rather than a structural property, and
`make test-fast` remains a target a developer can run and misread.

**Impact.** The most dangerous kind of green — one that is technically accurate and practically
misleading.

**Recommendation.**
1. Make the skip *loud*: a session-end summary that prints `N tests skipped for missing pipecat —
   this run did NOT cover the live-voice pipeline` and a non-zero-ish signal (e.g. a distinct exit
   annotation, or fail unless `THERAPY_ALLOW_PARTIAL=1`).
2. Rename `make test-fast` → `make test-host-partial`, so the name carries the caveat.
3. In CI, run the container lane only; never accept a run with pipecat skips as a gate.

---

### F-11 — Four giant test modules concentrate risk and destroy failure localisation.

**Severity: Medium**

`test_voice_turn_pipeline.py` (2,871), `test_pwa.py` (2,772), `test_pipecat_frames.py` (2,082),
`test_backgrounding_while_holding_preserves_an_unsent_partial.py` (1,766). Together, 9,491 lines —
16% of all test code in four files.

**Impact.** Sharding granularity is capped by file size; `--dist loadfile` cannot balance around
them. A module-scoped fixture failure in `test_pwa.py` takes out a quarter of the E2E lane. Merge
conflicts concentrate. And a 2,800-line file has no navigable structure — you cannot tell what it
covers without reading it.

**Recommendation.** Split by behaviour, not by size, using the prose-name convention the repo
already uses well. `test_pwa.py` in particular reads as a bucket that predates the naming convention
and should become 8–12 intent-named modules.

---

### F-12 — The lane definition is duplicated across six places with no single source of truth.

**Severity: Medium**

A "lane" is currently defined by:

| Where | What it says |
| --- | --- |
| `pyproject.toml:68-91` | marker names and descriptions |
| `pyproject.toml:67` | which lanes are opt-in (`addopts -m "not e2e and not topology"`) |
| `tests/conftest.py:67` | `_SUITES` — folder→marker auto-marking |
| `Makefile:67-141` | per-lane targets, host-vs-container, browser install |
| `tests/scripts/verify_lanes.py:31` | `LANES` dict: lane → (target, needs_container) |
| `tests/scripts/run_e2e_shards.py:29` | `"e2e and not t2"` marker expression |
| `docs/dev-quick-start.md`, `README.md`, `Makefile` header | prose descriptions |

`_SUITES` omits `topology` (so topology tests are *not* auto-marked and must hand-declare
`pytestmark`, unlike every other lane), and the Makefile header comment claims tests live under
`tests/suites/{unit,integration,dom,e2e,topology}` and are "auto-marked by folder" — which is false
for topology.

**Impact.** Adding a lane means six coordinated edits, and they will drift. They already have.

**Recommendation.** One declarative lane registry (`tests/lanes.toml` or a Python module) naming, for
each lane: folder, marker, default-selected yes/no, execution host (container/host), required
browsers, required services, and parallelism policy. The Makefile, `verify_lanes`, `run_e2e_shards`,
CI, and the docs generator all read it. This also makes lane documentation generatable rather than
hand-maintained.

---

### F-13 — Sixty-nine redundant `pytestmark` declarations survive the auto-marking that made them unnecessary.

**Severity: Low**

39 `pytest.mark.dom`, 15 `pytest.mark.integration`, 15 `pytest.mark.e2e` are hand-declared in files
whose folder already supplies the marker. `tests/conftest.py:60-66` explicitly notes that adding
`dom` to `_SUITES` makes the 47 hand-declarations no-ops — but they were left in place.

**Impact.** Ambiguity about which mechanism is authoritative; a new file may or may not carry one,
and nothing says which is right. Reviewers cannot tell whether a missing `pytestmark` is a bug.

**Recommendation.** Delete all suite-level `pytestmark` declarations and add a meta-test forbidding
them. Keep capability markers (`fake_clock`, `raw_metrics`, `block_service_worker`, `t1`/`t2`,
`topology_*`), which are genuinely per-file/per-test.

---

### F-14 — The marker vocabulary conflates four unrelated axes with no enforced grammar.

**Severity: Medium**

Thirteen markers mix:

- **Lane** — `unit`, `integration`, `e2e`, `dom`, `topology`
- **Role within a lane** — `topology_selfcheck`, `topology_control`, `topology_app`
- **Capability the test needs** — `raw_metrics`, `block_service_worker`, `fake_clock`
- **Device tier** — `t1`, `t2`

Nothing enforces that a topology test carries exactly one role, that `t1`/`t2` only appear with
`e2e`, or that `fake_clock` only appears with `dom`. `topology_app` is documented as "the SHIPPED APP
over a hostile network — *real e2e* that needs its own topology," which means the e2e/topology
boundary is defined by *mechanism* (does it need custom networks?) rather than by *question asked*
(does the shipped app work end to end?). Those are different taxonomies overlaid on one namespace.

**Recommendation.** Formalise the grammar and enforce it in `pytest_collection_modifyitems`: exactly
one lane marker (supplied by folder), zero-or-one role marker from the lane's declared role set,
capability markers validated against the lane's allowed set. Reconsider whether `topology_app` is
an e2e test with a network requirement rather than a topology test — under the proposed structure
(§3.1) it is a `system` test declaring a `network: isolated` capability.

---

### F-15 — Deadline enforcement uses `SIGALRM`, which silently no-ops off the main thread and blocks parallelisation.

**Severity: Medium**

`tests/utils/deadline.py` uses `signal.setitimer(ITIMER_REAL)`. It is honest about the limitation
("off it this does nothing rather than pretending"), and the nested-itimer restoration is carefully
done. But:

- It is POSIX-only and main-thread-only.
- Under `pytest-xdist`, workers are subprocesses (workable) but any threaded runner or async harness
  breaks it silently.
- A silently-inactive deadline is precisely the failure mode the module exists to prevent — a hung
  test waiting on nobody's limit — and there is no test asserting that the deadline is *armed* in
  the contexts that rely on it.
- Only the E2E lane uses it (`e2e_test_deadline`, 420 s). The integration lane — 572 tests, real
  servers, real sockets, 180 `sleep` calls — has no per-test deadline at all.

**Recommendation.** Replace with a thread-based watchdog that works everywhere (or adopt
`pytest-timeout`, which is battle-tested and integrates with xdist), and apply a per-lane default
deadline to every lane, not just E2E. Keep the excellent "waited Ns for X and it never came" message
— that framing is worth preserving.

---

### F-16 — Two different `_free_port` implementations with the same name and different semantics.

**Severity: Medium**

`tests/conftest.py:333` binds an ephemeral socket. `tests/suites/e2e/conftest.py:93` probes
`/health` on a fixed range because Docker's published range makes every port unbindable from the
host. Both are correct for their context; both are named `_free_port`; both are global to their
conftest, so an E2E test that takes the root `free_port` fixture gets a port the browser cannot
reach — with no error, just a hang.

At `55eb5184`, the 8100–8120 range is hardcoded in `compose.yaml:21` and
`tests/suites/e2e/conftest.py:77`, whose preceding comment says "the two must be changed together".
At `156d3bef`, the Python range is in `tests/utils/isolated_server.py:62`. This coupling
should be mechanical, not documented.

`_taken_ports` is a module-level `set` with no cleanup, so ports are never returned within a session.

**Recommendation.** One `PortBroker` in `tests/support/net/ports.py` with two explicit strategies
(`ephemeral()` and `published_range()`), a release path, and xdist-worker partitioning. Generate the
compose range from the same constant, or assert equality in a test.

---

### F-17 — Test-support code is scattered across five locations with no rule.

**Severity: Medium**

| Location | Contents | Nature |
| --- | --- | --- |
| `tests/utils/` | deadline, otel, manifest_contract, type_contracts | importable helpers |
| `tests/fixtures/` | metrics, audio, push_probe, emulator | pytest plugins |
| `tests/scripts/` | shard runner, lane verifier, gate checker, doc checker, loaded-arm, 5 `verify_*.py` | orchestration + one-off verifiers |
| `scripts/` | `watchdog.py`, `hostwatch.py` (production), `observability/*` (dev tooling) | mixed |
| `tests/suites/*/conftest.py` | `AppHarness`, `DEFAULT_API`, `_serve_isolated`, `ComposeProject` | large abstractions in config files |

The unit lane imports from `scripts.observability.*`; integration imports `scripts.watchdog` and
`scripts.hostwatch` (production code, correctly tested); `tests/fixtures/push_probe.py` imports
`tests.scripts.push_probe_server`. Stale `__pycache__` entries in `scripts/` for `loaded_arm`,
`run_e2e_shards`, and `verify_*` show these were recently moved from `scripts/` to `tests/scripts/`,
which means the split is actively churning and no rule governs it.

**Impact.** No engineer can answer "where does this new helper go?" without reading five
directories. That question will be asked on every change.

**Recommendation.** Three homes with a stated rule (§3.2):
- `src/therapy/` — anything shipped (`watchdog.py` and `hostwatch.py` are runtime supervisors and
  arguably belong here, or in a `deploy/` package, not in a bag called `scripts/`).
- `tests/support/` — importable test code, no pytest collection, unit-testable.
- `tests/tools/` — executable orchestration invoked by Make/CI, each with `main() -> int`.

---

### F-18 — The five `verify_*.py` scripts are an undeclared sixth lane.

**Severity: Medium**

`verify_longitudinal_loop.py` (445), `verify_memory_continuity.py` (398),
`verify_relay_connectivity.py` (194), `verify_voice_text_loop.py` (581) — 1,618 lines of
verification logic that is not pytest, not collected, not counted by `verify_lanes`, not in
`make check`, and mostly not in the Makefile (only `verify-longitudinal-loop` has a target;
`verify_relay_connectivity.py` is documented in the README as a raw `python …` invocation).

**Impact.** Real coverage that no gate knows about and no dashboard counts. It will rot exactly the
way the DOM lane rotted, and `verify_lanes` — built for that purpose — cannot see it.

**Root cause.** These are almost certainly *field verification* tools: they run against a live
deployment, need real hardware/network, and cannot be assertions in a hermetic suite. That is a
legitimate category — it is just an unnamed one.

**Recommendation.** Name it. Introduce a `field` or `smoke` category with its own directory, its own
Make targets, a uniform CLI contract (`--server`, `--json`, exit codes), and inclusion in the lane
registry with `default_selected: false, requires: live-deployment`. Where a verifier's logic is
pure, extract and unit-test it (as was already done for `run_e2e_shards` and `loaded_arm`).

---

### F-19 — The authoritative testing documentation is gitignored, and a committed gate validates it.

**Severity: High**

`.local/` is in `.gitignore` and contains 235 markdown files, including what the code cites as
canonical: `.local/voice-messaging/test-harness.md` (referenced by [E2E conftest at audit](https://github.com/jsugg/TheraPy/blob/8c163564d878ba4047eb923dcbbc34cc4aaf3840/tests/suites/e2e/conftest.py#L22)
and by `compose.yaml:17`),
`.local/handoff/TEST-AUDIT.md`, `.local/handoff/FIXTURE-BEST-PRACTICES.md`,
`.local/voice-e2e-lane-spec.md`, `.local/complete-test-gap-analysis.md`.

`tests/scripts/check_docs.py` — a *committed* script wired into the developer workflow — points
`DOCS` at `.local/voice-messaging` and enforces revision-log integrity and citation resolution over
documents that do not exist in a fresh clone.

Meanwhile the committed `docs/` contains no description of the test architecture at all.
`docs/dev-quick-start.md` (491 lines, "the canonical developer guide") covers the edit loop,
telemetry planes, and everyday commands, but has no section on lanes, suite boundaries, fixture
placement, or how to add a test.

**Impact.** A new senior engineer cloning this repository cannot learn the test architecture from the
repository. They would have to reverse-engineer it from 1,004-line conftests. The excellent reasoning
that exists — and it is genuinely excellent — is either in `.local/` (invisible) or in docstrings
(discoverable only by reading the file you already found).

`check_docs.py` will also fail or no-op silently for anyone but the owner, which makes it a gate that
cannot be trusted.

**Recommendation.**
1. Write `docs/testing.md`: the lane table, the decision rule for "which lane does my test go in?",
   fixture placement rules, the host/container split and why, how to add a lane, how to debug each
   lane. Generate the lane table from the registry (F-12).
2. Promote the durable architectural reasoning out of `.local/` into `docs/` (the *rationale* is
   product knowledge; the *working notes* can stay private).
3. Either move `check_docs.py`'s targets into the repo or move `check_docs.py` out of it. A committed
   gate must operate on committed inputs.

---

### F-20 — Autouse app-coupled guards run in lanes where they are meaningless.

**Severity: Medium**

`otel_isolation`, `telemetry_isolation`, `broad_log_isolation`, and
`_every_observation_survives_the_manifest` are autouse at the root conftest, so they run for all
1,099 tests — including the 250 DOM tests (a blank page with one JS file, no Python app involved)
and the 68 E2E tests (the app runs in a *different process*, in a container).

Each guard imports app modules (`therapy.observability.telemetry`,
`therapy.observability.logging`). The DOM lane's entire premise is that it does not stand up the
app; these fixtures quietly reintroduce that import dependency.

**Impact.** Per-test overhead in the lanes that most need to be fast; a conceptual leak that
undermines the DOM lane's stated boundary; and a coupling that means an app-side import error breaks
the client lane.

**Recommendation.** Scope the guards to the lanes where they mean something. With a `tests/support/`
package this is trivial: `tests/suites/unit/conftest.py` and `tests/suites/integration/conftest.py`
register the observability guard plugins; the root conftest carries only what is genuinely universal
(`repo_root`, deadline policy, marker validation).

Likewise, `tests/fixtures/emulator.py` and `push_probe.py` are registered globally via
`pytest_plugins` but are exclusively T2/push-lane concerns.

---

### F-21 — Naming conventions are split within every lane.

**Severity: Low**

Two incompatible file-naming styles coexist: prose behavioural sentences
(`test_a_held_turn_records_more_than_silence.py`) and terse nouns (`test_avatar_clipping.py`).

| Lane | Prose | Terse |
| --- | ---: | ---: |
| unit | 1 | 22 |
| integration | 17 | 58 |
| dom | 14 | 33 |
| e2e | 13 | 3 |
| topology | 0 | 4 |

The prose style is clearly newer and clearly better — it states an invariant, which is the whole
point. But the mix means a reader cannot predict a filename, and grep-by-topic and grep-by-behaviour
both return partial results.

**Recommendation.** Adopt prose behavioural names for behaviour tests and terse names for
*contract/meta* tests (schemas, manifests, architecture) — and write the rule down. Migrate
opportunistically; a big-bang rename destroys `git blame` for 174 files and is not worth it.

---

### F-22 — E2E throughput is dominated by full container restarts between shards.

**Severity: Medium**

`run_e2e_shards.py` restarts the entire `therapy` service and waits for health between every shard.
With 68 tests at shard sizes of 12 (chromium) and 6 (firefox), that is roughly a dozen restarts per
full run, each costing a `docker compose restart` plus a health poll (up to 60 s allowed).

**Impact.** A large fixed cost that grows linearly with test count, applied to work the shards were
*already* isolating via fresh servers per fixture. It also makes the lane globally exclusive: nothing
else can use the container while E2E runs.

**Root cause.** Restarting the product container is a blunt instrument standing in for "reclaim
leaked resources." The actual leak — orphaned in-container server processes — was separately and
correctly fixed by `_stop_container_server`.

**Recommendation.** Measure what the restart is actually buying now that `_stop_container_server`
exists. If it is only reclaiming memory, replace it with a targeted assertion (no orphan
`therapy.server` processes, RSS under a threshold) that fails loudly and restarts *conditionally*.
An unconditional restart hides the regression it was added to work around.

---

### F-23 — Coverage measures only `src/therapy`, with one global floor.

**Severity: Medium**

`--cov=therapy --cov-fail-under=85`. Two gaps:

1. **Uniform floor.** 85% across a codebase where `observability/routing.py` is a privacy boundary
   and `perception/emotion.py` is a roadmap stub is the wrong instrument. The privacy-critical
   modules should be at or near 100% with a per-module floor; `pyproject.toml` already carries
   per-file `omit` entries, so the concept is understood.
2. **No signal on 59k lines of test infrastructure.** `AppHarness`, `pwa_harness.py` (954),
   `relay_probe.py` (722), `turn_edge.py` (692), `loaded_arm.py` (1,338) are production-grade
   software with no coverage measurement. Some *is* unit-tested (`test_loaded_arm.py`,
   `test_e2e_shards.py` — good), most is not.

**Recommendation.** Per-package coverage floors (`--cov-fail-under` per path via a small checker, or
`coverage`'s `fail_under` with contexts). Add `tests/support` to the coverage scope with its own
floor so shared harness code is held to a standard.

---

### F-24 — 180 raw sleeps concentrated in the largest modules.

**Severity: Medium**

`test_voice_turn_pipeline.py` has 34; `test_pwa.py` has 19. The repo *has* the right abstraction —
`wait_until(predicate, timeout)` in the root conftest, plus a DOM `fast_forward` for virtual time —
but it is not consistently used.

**Impact.** Every fixed sleep is either flake (too short on a loaded machine) or waste (too long on a
fast one). In an aggregate suite, it is both. Under future parallelisation (F-05), machine contention
rises and every marginal sleep becomes a flake.

**Recommendation.** Ban bare `time.sleep`/`page.wait_for_timeout` in test bodies via a lint rule
(ruff `flake8-bandit`-style custom check or a meta-test), with an explicit allowlist for the cases
that genuinely need wall-clock (rate limiters, debounce windows) requiring a comment. Route
everything else through `wait_until` / Playwright's auto-waiting assertions.

---

### F-25 — `check_gates.py` hardcodes a single test file path as the definition of coverage.

**Severity: Low**

`tests/scripts/check_gates.py:27`: `E2E = ROOT / "tests/suites/e2e/test_pwa.py"`. The "covered"
gates assert that a judging test *still exists* by grepping that one file.

**Impact.** Splitting `test_pwa.py` (which F-11 recommends) silently breaks the gate — or worse,
silently passes it while the tests move elsewhere. The gate is coupled to a filename rather than to
a capability.

**Recommendation.** Have gates reference tests by node id or by a marker/registry
(`@pytest.mark.gate("G-10")`), resolved through collection rather than through grep.

---

### F-26 — `BASE_URL` defaults to port 3000, which Compose publishes to Grafana.

**Severity: Low**

At `55eb5184`, `tests/suites/e2e/conftest.py:61` sets
`BASE_URL = os.getenv("E2E_BASE_URL", "http://localhost:3000")`, and
`tests/fixtures/emulator.py:13` sets `APP_PORT = os.getenv("E2E_APP_PORT", "3000")`.
At that revision, `compose.yaml:142` publishes Grafana on `127.0.0.1:3000` under the
`observability` profile.

The conftest default supplied the context base URL and permission origin
(`tests/suites/e2e/conftest.py:897-899` at `55eb5184`). At `156d3bef`,
`tests/suites/e2e/conftest.py:109-117` explains its removal: tests navigate to absolute isolated-server
URLs, so the live defect was granting microphone and notification permissions to the wrong origin.
`tests/suites/e2e/browser_fixtures.py:599-620` now grants them for the test server's origin.

**Recommendation.** Move the push lane onto the published E2E range, or at minimum assert at fixture
setup that the target answers `/health` with the app's signature.

---

### F-27 — No `pytest.ini` marker validation for capability/lane compatibility, and no `--strict-config`.

**Severity: Low**

`--strict-markers` is set (good). But nothing validates *combinations*, and `filterwarnings` is
unconfigured, so warnings — including deprecations from pytest, Playwright, OTel, and Pipecat —
accumulate invisibly. In a suite this size that is a slow-motion upgrade cliff.

**Recommendation.** Add `filterwarnings = ["error", ...]` with a documented, time-boxed ignore list,
and `--strict-config`.

---

### F-28 — Makefile target aliasing doubles the surface with no added meaning.

**Severity: Low**

`test-unit`/`unit`, `test-integration`/`integration`, `test-dom`/`dom`, `test-e2e`/`e2e`,
`test-topology`/`topology` — every lane has two names. `make help` lists both, so the visible command
surface is 40% larger than the actual capability set.

**Recommendation.** Pick one convention (`make test LANE=dom` is the most scalable, since it survives
adding lanes without adding targets) and keep at most a handful of aliases for muscle memory.

---

## 3. Proposed Architecture

I am not constraining this to incremental change, per the brief. Three things are worth preserving
wholesale — the guard-fixture philosophy, the metric-manifest contract, and the executable
architecture boundaries. Almost everything else benefits from a clearer skeleton.

### 3.1 Lane taxonomy: define lanes by the question they answer, not by the tool they use

The current taxonomy mixes both. `dom` and `e2e` are both Playwright; `topology_app` is explicitly
"real e2e that needs its own topology." Proposed:

| Lane | Question it answers | Process shape | Budget | Default |
| --- | --- | --- | --- | --- |
| `unit` | Does this decision function produce the right verdict? | in-process, no I/O | < 10 ms | yes |
| `component` | Does the app wire its parts together correctly? | in-process app + TestClient + tmp SQLite | < 1 s | yes |
| `client` | Does one client module behave correctly against a real DOM? | blank page + one JS file | < 100 ms | yes |
| `system` | Does the shipped app work for a person, end to end? | real server + real browser | < 60 s | opt-in |
| `network` | Does it work when the network is hostile? | isolated Docker topologies | < 5 min | opt-in |
| `field` | Does the *deployed* instance work? | live target, non-hermetic | n/a | manual |
| `meta` | Do our own rules and tools hold? | AST/static/tooling | < 1 s | yes |

Renames: `integration` → `component` (the current name is the least informative word in testing);
`dom` → `client` (says what it tests, not what technology); `e2e` → `system`; `topology` → `network`.
New: `field` (F-18) and `meta` (F-09).

`network` becomes a *capability* that a `system` test can request, not a competing lane — which
dissolves the `topology_app` ambiguity. `topology_selfcheck` becomes a `network`-lane precondition
run first, whose failure aborts the lane rather than being reported alongside it.

### 3.2 Directory structure with one rule per location

```
tests/
  lanes.toml                  # THE lane registry — single source of truth (F-12)
  conftest.py                 # marker grammar + repo_root + lane deadline policy. Nothing else.

  suites/                     # collected. Test modules only. No importable definitions.
    unit/ component/ client/ system/ network/ field/ meta/
      conftest.py             # ~20 lines: registers this lane's support plugins

  support/                    # importable, never collected, unit-testable, type-checked
    paths.py                  # ONE anchored REPO_ROOT (F-01, F-03)
    app/                      # TestClient, data_dir, singleton reset
    observability/            # otel provider, exporter, guards, manifest contract
    browser/
      spec.py                 # BrowserSpec dataclass (F-07)
      factory.py              # one page fixture, cached by launch-relevant spec
      harness.py              # AppHarness, moved out of conftest (F-06)
      api_defaults.py         # DEFAULT_API
    servers/
      isolated.py             # IsolatedServer: lifecycle, log, journal, guaranteed teardown
      ports.py                # PortBroker: ephemeral | published-range, xdist-aware (F-16)
      scratch.py              # ScratchRoot: create, name, prune-by-age (F-04)
    topologies/               # ComposeProject, relay probe, turn edge, pwa harness
    timing/
      deadline.py             # thread-based, works under xdist (F-15)
      waiting.py              # wait_until, poll_until, virtual clock
    contracts/                # typed protocols for partially typed deps

  experiments/                # NOT gates. Measurement, not verification. (F-08)
    conftest.py
    resource_arms/            # CPU pinning, cgroup evidence, loaded-arm

  tools/                      # executables invoked by Make/CI. Each has main() -> int.
    run_shards.py  verify_lanes.py  check_gates.py  prune_scratch.py

  data/                       # golden corpora, audio fixtures
```

**The rule, stated once:** if it can be imported, it lives in `support/`. If it is collected, it
lives in `suites/`. If it is executed, it lives in `tools/`. A `conftest.py` may contain fixture
*registration* and nothing else. Enforce all four with meta-tests — the AST machinery already exists.

### 3.3 The lane registry

```toml
[lanes.client]
folder      = "client"
marker      = "client"
selected    = true
host        = "container"
browsers    = ["chromium"]
parallelism = "loadfile"
deadline_s  = 30
roles       = []
capabilities = ["fake_clock", "raw_metrics"]

[lanes.network]
folder      = "network"
marker      = "network"
selected    = false
host        = "host"
services    = ["docker-daemon"]
parallelism = "serial"
deadline_s  = 600
roles       = ["selfcheck", "control", "app"]
role_required = true
```

Consumed by: `Makefile` (target generation), `tools/verify_lanes.py`, CI matrix generation, the
marker-grammar validator in the root conftest, and `docs/testing.md` (generated table). Adding a lane
becomes one edit instead of six.

### 3.4 Fixture architecture: services, not fixture soup

Replace the current pattern (many similar fixtures, each doing setup inline) with small service
objects that fixtures merely *hand out*:

- **`IsolatedServer`** — owns port allocation, scratch dir, env construction, health/warmth waiting,
  log and journal access, and teardown (including in-container orphan reaping). Context manager, so
  cleanup is structural. Both `system` and `field` lanes use it; `experiments` composes it.
- **`BrowserFactory`** — resolves a `BrowserSpec` to a cached browser plus a fresh context. One
  fixture, marker-driven.
- **`ScratchRoot`** — allocates named, traceable directories and prunes by age at session start.
- **`PortBroker`** — strategy-based, worker-partitioned, with release.

Each is a plain class, unit-testable in the `meta` lane without pytest magic. This is the abstraction
the system is currently missing: it has excellent *policies* embedded in fixtures, and no *objects*
that own them.

### 3.5 Missing test categories

| Category | Why it is missing today | What it would catch |
| --- | --- | --- |
| **Property-based** (Hypothesis) | absent entirely | Language detection, turn state machine, endpointing, dedup/redelivery, memory retrieval ranking — all have large input spaces covered by hand-picked examples |
| **Persistence compatibility** | no migration tests found | The SQLite journal and session store are the source of truth for a therapy app. A schema change that silently drops the owner's history is the worst bug this project can ship, and nothing tests old-data-new-code |
| **API contract snapshot** | none | The PWA and server evolve together; an OpenAPI/DataChannel-message-schema snapshot catches breaking changes to the one interface with two independent implementations |
| **Commit lane (< 60 s)** | none | `unit` + `meta` + a smoke subset, wired to `pre-commit`. Today the fast gate is lint-only and the real gate is a full container suite at push time — a large gap in the middle |
| **Accessibility** | none | A voice-first app for neurodiverse users, with an entire `client` lane already driving a real DOM, and no axe-core assertions |
| **Flake surveillance** | none | Nothing records per-test pass/fail history, so flakiness is anecdotal ("at least one node passes alone and fails in company" is in a comment, not in data) |

Redundant/overlapping today: the six `test_observability_*` unit modules plus seven
`test_observability_*` integration modules plus `scripts/observability/*` tests — 13 files whose
boundaries are unclear from names alone. Worth a consolidation pass into `meta` (schema/config/
routing rules) vs `component` (the pipeline actually emitting them).

### 3.6 CI topology

```
static      : ruff + pyright (container)                          ~2 min   every push
fast        : unit + meta + component, xdist -n auto              ~5 min   every push
client       : client lane, xdist --dist loadfile                  ~4 min   every push
coverage    : fast+client with per-package floors                  ~8 min   every push
system      : sharded system lane, chromium+firefox               ~25 min  merge queue / nightly
network     : network lane (needs docker-in-docker or a runner)   ~15 min  nightly
experiments : resource arms, calibration                          n/a      manual, never a gate
field       : verify_* against a live target                      n/a      manual, pre-release
```

Git hooks reduce to: `pre-commit` → the commit lane (< 60 s); `pre-push` → `make check`. Both become
*conveniences* that mirror CI rather than *the* gate. The no-attribution/data-safety checks in the
current hooks are good and should stay, and should also run in CI so they cannot be bypassed.

### 3.7 What I would deliberately *not* change

- The guard-fixture pattern. Scope it (F-20), do not weaken it.
- The metric manifest contract and its autouse validator.
- `test_architecture.py` — extend it, it is the cheapest leverage in the repo.
- The prose naming convention for behaviour tests. Standardise on it (F-21).
- The host/container split for browsers. It is evidence-backed. It should become a *declared
  capability* in the lane registry rather than a hardcoded `$(VENV)` in the Makefile, so a CI runner
  can satisfy it differently.
- The documented-with-measurements constant style. It should be the house rule.

---

## 4. Prioritized Roadmap

Sequenced by dependency, not just by severity. Items marked **⛓** unblock later work.

---

### High priority

**H1. Fix the topology lane path constants.** *(F-01)*
One-line change; restores 4,044 lines of infrastructure. Do this first because it is free.
No dependencies.

**H2. ⛓ Introduce `tests/support/paths.py` with one anchored `REPO_ROOT`; migrate all 24
`parents[N]` sites; add a meta-test banning the pattern.** *(F-01, F-03)*
Depends on H1 (so the fix is not re-broken). Unblocks every later file move — do not attempt any
restructuring before this lands.

**H3. ⛓ Stand up CI with the `static` + `fast` + `client` jobs.** *(F-02)*
Independent of H1/H2 and can proceed in parallel. Everything downstream that claims "and it is
enforced" depends on this existing. Start narrow: the three cheap jobs, running the existing Make
targets unchanged. Do not try to containerise the system/network lanes in the first pass.

**H4. Scratch lifecycle: prune-by-age, traceable names, `make clean-scratch`.** *(F-04)*
Depends on nothing. Reclaims 7.9 GB and removes an active operational hazard. Small.

**H5. ⛓ Create `tests/support/`; move `AppHarness`, `DEFAULT_API`, `SPOKEN_SENTENCE`,
`_serve_isolated`, `ComposeProject` out of conftests; add meta-tests forbidding conftest and
test-module imports.** *(F-06, F-17)*
Depends on H2. This is the structural keystone — F-07, F-08, F-15, F-16, F-20, and the whole of §3.2
are much cheaper afterwards. Expect a large but mechanical diff across 50+ files; land it as one
commit with no behaviour change so review is a rename review.

**H6. Loud partial-run reporting; rename `make test-fast` → `make test-host-partial`.** *(F-10)*
Depends on nothing. Cheap, and removes a false-green that CI (H3) will otherwise inherit.

**H7. Write `docs/testing.md`; move durable rationale out of `.local/`; fix or relocate
`check_docs.py`.** *(F-19)*
Depends on H5 and F-12 for the structure it describes, but the *host/container split*, *lane
purposes*, and *how to add a test* sections can be written immediately and should be — they are the
onboarding blocker. Split into two commits accordingly.

**H8. Extract the resource-arm/loaded-arm machinery to `tests/experiments/`.** *(F-08)*
Depends on H5 (needs `support/servers/`). Removes ~250 lines and three env-var branches from the
critical path of every system test.

*Order: H1 → H2 → (H3 ∥ H4 ∥ H6) → H5 → (H7 ∥ H8).*

---

### Medium priority

**M1. ⛓ Introduce `tests/lanes.toml` and make the Makefile, `verify_lanes`, `run_shards`, the marker
validator, and CI read it.** *(F-12, F-14, F-28)*
Depends on H3 (so CI consumes it from day one). Unblocks M2, M5, and the generated docs in H7.

**M2. Replace the ten browser fixtures with `BrowserSpec` + factory.** *(F-07)*
Depends on H5. Large quality-of-life and wall-clock win; also a prerequisite for making the system
lane parallel-safe.

**M3. ⛓ Replace SIGALRM deadlines with a thread-based watchdog (or `pytest-timeout`); apply a default
per-lane deadline everywhere.** *(F-15)*
Depends on H5. Blocks M4.

**M4. Adopt `pytest-xdist` for `unit`, `component`, and `client`.** *(F-05)*
Depends on M3 (deadlines), plus per-worker OTel exporters and the port broker (M6). The single
largest developer-experience win in the report; also the one with the most prerequisites, which is
why it is here rather than in High.

**M5. Unify port allocation behind one `PortBroker`; derive the compose range from one constant.**
*(F-16)*
Depends on H5. Prerequisite for M4.

**M6. Scope the autouse observability guards to the lanes that need them.** *(F-20)*
Depends on H5. Restores the client lane's stated boundary and cuts per-test overhead.

**M7. Name the `field` lane; give the `verify_*` scripts a uniform CLI, Make targets, and registry
entries.** *(F-18)*
Depends on M1.

**M8. Per-package coverage floors; add `tests/support` to coverage scope.** *(F-23)*
Depends on H5 (so there is a `support` package to measure) and H3.

**M9. Split the four >1,700-line modules by behaviour; fix `check_gates.py` to resolve tests by
marker/node id rather than filename.** *(F-11, F-25)*
Do F-25 *before* the split, or the gate breaks silently.

**M10. Ban bare sleeps outside an allowlist; route through `wait_until`.** *(F-24)*
Depends on nothing, but is most valuable immediately before M4 — parallelisation converts marginal
sleeps into flakes.

**M11. Measure whether the inter-shard container restart is still earning its cost; make it
conditional on an explicit resource assertion.** *(F-22)*
Depends on nothing. Potentially a large system-lane wall-clock win.

*Order: M1 → (M2 ∥ M5 ∥ M6 ∥ M11) → M3 → M4; (M7 ∥ M8 ∥ M9 ∥ M10) anytime after their deps.*

---

### Low priority

**L1. Delete the 69 redundant `pytestmark` declarations; enforce with a meta-test.** *(F-13)*
Depends on M1 (marker grammar).

**L2. Standardise file naming; write the rule down; migrate opportunistically.** *(F-21)*
Depends on H7 (the rule needs somewhere to live).

**L3. Turn on `filterwarnings = error` with a time-boxed ignore list; add `--strict-config`.** *(F-27)*
Best done right after H3, so the ignore list is established against a known-clean CI baseline.

**L4. Collapse the Makefile alias pairs; move to `make test LANE=<name>`.** *(F-28)*
Depends on M1.

**L5. Move the push lane off port 3000 or assert the target's identity at setup.** *(F-26)*

**L6. New categories, in this order of value: persistence-compatibility → property-based (Hypothesis)
on the turn/endpointing/language state machines → commit lane → API contract snapshot →
accessibility → flake surveillance.** *(§3.5)*
Persistence compatibility is arguably High on risk grounds — silently losing the owner's history is
the worst outcome this codebase can produce — and is listed here only because it depends on the lane
structure landing first. Promote it if that dependency clears early.

**L7. Rename lanes (`integration`→`component`, `dom`→`client`, `e2e`→`system`,
`topology`→`network`); split `meta` out of `unit`.** *(§3.1, F-09)*
Deliberately last. It is the change with the highest churn-to-immediate-value ratio and it invalidates
every path in muscle memory, in `.local/` notes, and in shell history. Do it once the registry (M1)
makes it a single edit, or decide the current names are good enough and skip it — the *taxonomy*
matters more than the *vocabulary*.

**L8. The F-09 rebalancing — extracting pure decision functions from handlers and Pipecat processors
so they can be unit-tested — is the largest item in this report and is a product-architecture
change.** It should not be a project. It should be a standing rule applied to each new turn/session
behaviour, with three or four retrofits chosen by traffic. Revisit as a program only if the
`component` lane's serial runtime becomes the binding constraint after M4.

---

## Closing assessment

This is a test system built by someone who has been burned by exactly the right things and responded
by encoding the lesson structurally rather than remembering it. The guard fixtures, the manifest
contract, the executable architecture boundaries, and the evidence-backed constants are all better
than industry median by a wide margin.

What it lacks is not rigour — it has more rigour than most systems twice its age — but *skeleton*.
There is no single source of truth for what a lane is, no designated home for importable test code,
no anchored path resolution, and no execution environment other than one developer's laptop. The
result is that excellent local decisions have accumulated into 1,004-line and 832-line conftests, six
copies of the lane definition, five locations for helpers, and one entirely dead lane that every
dashboard reports as healthy.

The good news is that the fixes are mostly structural rather than conceptual. The reasoning is
already correct and already written down — it just needs somewhere to live that is not a config file
and not a gitignored directory.

Answering the brief's question directly — *would an experienced engineer understand how to extend
this test system without reading half the repository?* — today, no: they would have to read
`tests/conftest.py`, both large conftests, the Makefile, `pyproject.toml`, and four scripts, and they
still would not find the fixture-placement rule, because it does not exist in writing. After H5 and
H7, yes.
