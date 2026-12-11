# Testing Architecture Audit — Addendum I

Response to the preliminary review of `docs/testing-architecture-audit.md`. Point-by-point, in the
order raised. Where a finding is superseded, the original text should be read through this document.

**Naming convention adopted throughout:** `tests/settings/` (not `support/`), consistent with the
existing `tests/{data,fixtures,scripts,suites,utils}` layout.

---

## F-01 — Accepted, with the enforcement dropped

Fix confirmed: `parents[3]` + `tests/suites/topology/compose.yaml`, 7 passed / 3 skipped.

Agreed on not banning `parents[`. It is a legitimate idiom and a ban punishes the honest use to
prevent the careless one. The failure mode was not `parents[N]` — it was **`parents[N]` combined
with a hand-written relative path that duplicated knowledge the constant already had.** Two
independent encodings of the same fact drifted apart.

Revised recommendation: `tests/settings/paths.py` exports the anchored roots, and modules import
them instead of recomputing:

```python
# tests/settings/paths.py
REPO_ROOT   : Path  # anchored on pyproject.toml, with the stale-bind-mount fallback
TESTS_ROOT  : Path  # REPO_ROOT / "tests"
SUITES_ROOT : Path
DATA_ROOT   : Path  # tests/data — audio + observability corpora
SCRATCH_ROOT: Path  # .e2e-tmp
STATIC_ROOT : Path  # src/therapy/server/static
```

Nothing forbidden; the correct thing simply becomes shorter than the incorrect thing. The 3 skips in
the topology run are worth a look separately — with only 10 tests in the lane, a 30% skip rate may be
a legitimate capability gate or may be a second latent break.

---

## F-02 — Withdrawn as a finding; retained as a dated assumption

Accepted. Local-only development makes CI premature, and building it now would encode this machine's
characteristics (the 6% renderer crash rate, the shard sizes, the CPU pinning) into a pipeline that
would then need re-deriving anyway.

The one thing worth doing now costs nothing: keep the gate logic in `make` targets rather than in
hook bodies, so that when CI does arrive it calls the same entry points. That is already true today —
`pre-push` shells `make lint typecheck coverage`. No action required. I am reclassifying F-02 from
**Critical** to **deferred by decision**, and the roadmap item H3 is removed rather than
re-prioritised.

Consequence for the rest of this document: several later recommendations were partly justified by
"CI will need this." Those justifications are withdrawn; where a recommendation survives on
local-workflow grounds alone, I say so explicitly.

---

## F-03 / F-16 — Accepted, using `tests/settings/`

`tests/settings/paths.py` and `tests/settings/ports.py`. Test data stays under `tests/data/` — agreed,
and `DATA_ROOT` in `paths.py` should point there so the correct location is the discoverable one.

On ports specifically, the concrete deliverable is small:

```python
# tests/settings/ports.py
E2E_PORT_RANGE = range(8100, 8121)   # published by compose.yaml — the ONE definition
```

`compose.yaml` cannot import Python, so the coupling cannot be fully mechanised. The cheap
substitute is a test in the `unit` lane that parses `compose.yaml` and asserts the published range
matches `E2E_PORT_RANGE` — the repo already parses YAML/config in
`test_observability_provisioning.py`, so this fits existing practice rather than introducing it.

---

## F-04 — Accepted, no change

---

## F-05 — Accepted and narrowed to `unit` + `integration`

Agreed that `dom` and `e2e` should stay serial for now. Two additional reasons beyond yours, both
mechanical:

- `dom_browser` is **module-scoped for a load-bearing reason** (`sync_playwright()` holds an asyncio
  loop open; session scope poisons every later `asyncio.run()`). Under `--dist loadfile` that
  property is preserved, so `dom` would probably work — but "probably" is not worth spending on a
  lane that is already fast per test.
- `e2e` shares one session-scoped `e2e_server` across all 32 `test_pwa.py` tests plus a shared
  `real_voice_server`. Parallelising it means either N servers (memory) or shared-server contention,
  which is exactly what `real_voice_server`'s docstring says blew every latency budget in the lane.

For `unit` + `integration`, the prerequisites are narrower than I originally stated:

| Prerequisite | Status |
| --- | --- |
| Per-worker OTel exporter | **Needed.** `tests/utils/otel.py` owns one process-wide provider. Under xdist each worker is a separate process, so this works unchanged — verify, do not assume. |
| Port allocation | Root `free_port` binds ephemeral — process-safe already. No change. |
| `data_dir` isolation | `tmp_path` is already worker-unique. No change. |
| Deadlines | See F-15 — probably a non-issue, and there is already a test that proves it either way. |
| `THERAPY_EMBEDDINGS_CACHE_DIR` | Session-scoped autouse, shared path, read-mostly. Concurrent first-download by N workers is the one real hazard; needs a file lock or a pre-warm step. |

Suggested first move: `make test-integration ARGS="-n 4 --dist loadfile"` as an experiment, not a
default. If it is clean, make it the default for that target only.

---

## F-06 — Correction accepted; the finding survives on a different and stronger mechanism

You are right that I under-read this. The 46 imports are not convenience — every one of them exists
because the strict typing policy requires `app: AppHarness` on fixture parameters, and pyright
cannot resolve that annotation without a real import. The import is *mandatory*, not casual. My
framing ("conftest is a config file, don't import from it") was generic advice that ignored the
constraint that forces it.

The constraint makes the finding worse, not better, and there is a concrete mechanism I should have
verified the first time:

**There is no `__init__.py` anywhere under `tests/` (confirmed: zero), and `importmode` is left at
pytest's default `prepend`.** So the dom conftest is loaded **twice, as two distinct module
objects**:

- pytest loads it as top-level module `conftest` (rootdir-relative, `prepend` mode, no package).
- The 46 test modules load it again as `tests.suites.dom.conftest`, via the `sys.path.insert` in
  `tests/conftest.py:92-94`.

Consequences that are real today:

1. There are **two `AppHarness` classes**. The `app` fixture yields an instance of
   `conftest.AppHarness`; every annotation says `tests.suites.dom.conftest.AppHarness`. Pyright
   resolves by file path and sees one class, so the strict type checker cannot detect the split.
2. Module-level state is duplicated: `DEFAULT_API`, `SHOTS`, `INSTRUMENT_MICROPHONE`, and the
   `itertools.count()` page counter all exist twice. The counter is the one that would bite —
   two independent sequences producing colliding ids.
3. `isinstance(x, AppHarness)`, `except SomeConftestError`, `@dataclass` identity, and
   `Protocol` runtime checks would all silently misbehave. None are used today, so this is latent —
   but it is latent in the one file 46 others depend on.

The same shape applies to `from tests.conftest import capture_broad_log` (4 sites) and
`from tests.suites.e2e.conftest import SPOKEN_SENTENCE`.

**Revised recommendation, in your conventions:** move `AppHarness` and the DOM lane's shared
constants into `tests/utils/` — which is exactly the pattern you identified as correct and which
already holds `deadline.py`, `otel.py`, `manifest_contract.py`, `type_contracts.py`:

```
tests/utils/dom_harness.py     # AppHarness, DEFAULT_API, INSTRUMENT_MICROPHONE, _wait_for_client
```

`tests/suites/dom/conftest.py` then keeps only `dom_browser`, `load_ui`, `app`, and `SHOTS` — the
fixtures — and drops from 832 lines to roughly 200. The 46 imports change target and become
single-instance. No behaviour changes, no test bodies change, and the double-import class of bug
disappears for the largest shared abstraction in the repo.

Same treatment, same reason: `SPOKEN_SENTENCE`/`SPOKEN_SENTENCE_WAV` → `tests/utils/spoken.py` (or
`tests/settings/paths.py` for the path half); `capture_broad_log` → `tests/utils/broad_log.py`.

No meta-test proposed. The double-import problem is *solved by the move*, not by a rule.

---

## F-07 — Accepted; here is the migration that does not break anything

Agreed on doing it carefully. The safe sequence, given that every one of the ten fixtures is
function-scoped and independent:

**Step 1 — inventory, no code change.** The ten fixtures reduce to five orthogonal axes:

| Fixture | engine | channel | mic | service_workers | viewport | permissions |
| --- | --- | --- | --- | --- | --- | --- |
| `speaking_page` | chromium | default | file (WAV) | allow | default | mic, notif |
| `webrtc_page` | chromium | default | fake device | allow | default | mic, notif |
| `full_user_journey_page` | chromium | `chromium` | fake device | **block** | default | mic, notif |
| `connection_robustness_page` | chromium | `chromium` | none | **block** | default | — |
| `trace_correlation_page` | chromium | `chromium` | fake device | allow | default | mic |
| `service_worker_page` | chromium | `chromium` | none | allow | default | — |
| `installability_page` | chromium | default | none | allow | default | — |
| `touch_page` | chromium | default | none | **block** | 390×844 + touch | — |
| `telemetry_page` | chromium ∥ firefox | `chromium`/— | none | allow | default | — |
| `voice_page` | chrome (persistent) | `chrome` | fake capture | allow | default | mic, notif |

Two genuine outliers: `telemetry_page` is parametrised across engines, and `voice_page` uses a
*persistent context* (push subscriptions must survive). Everything else is one shape with different
flags — and `trace_correlation_page` is the only one missing `--disable-dev-shm-usage`, which is
almost certainly an oversight rather than a decision.

**Step 2 — add the factory alongside the existing fixtures, changing nothing.** New
`tests/utils/browser.py` with a frozen `BrowserSpec` and a `launch(spec)` helper.

**Step 3 — reimplement each of the ten fixtures as a one-line call to the factory, keeping its
name and signature.** Every test keeps working; the diff is confined to `e2e/conftest.py`; a full
`make test-e2e` run before and after is a true A/B. If a lane goes red, exactly one fixture body
changed and the blame is unambiguous.

**Step 4 (optional, later) — collapse the names.** Only after step 3 has been green through a full
run. Tests migrate to `@pytest.mark.browser(...)` + a single `page` fixture one file at a time. Or
not at all: after step 3 the duplication is already gone, and ten thin named aliases over one
factory is a defensible end state. Steps 1–3 capture ~90% of the value at ~10% of the risk.

**Deliberately excluded from the refactor:** `voice_page`/`voice_ctx`. Persistent contexts have
different lifecycle semantics and only one consumer lane. Leave them alone.

The browser-caching idea from the original report (share a process across identical specs) should be
a **separate change after step 4**, not folded in — it changes isolation semantics and deserves its
own before/after.

---

## F-08 — Rationale for "experiment", and a correction on the proposed location

Your challenge is fair; here is the actual reasoning, which I compressed too far.

**The distinction is what a red means and what a human does about it.**

In a correctness test, a failed assertion means *the product is wrong* and the response is to fix the
product. Look at what `_finish_resource_arm_server_evidence` asserts:

```python
assert cpu_ticks > 0, "the resource-arm server did no observable CPU work"
assert observation_seconds > 0, "the resource-arm observation window did not advance"
assert in_flight_confirmed, "the pinned server did not accumulate the predeclared in-flight
                             runqueue pressure"
```

None of these say anything about TheraPy. They say **the measurement conditions were not met** —
the machine was not loaded enough, the window was too short, the affinity did not take. The correct
response is to re-run or re-calibrate, never to change product code. That is the definition of an
experiment: a procedure whose failure invalidates the *observation*, not the *subject*.

Two corroborating signals: the code is entirely env-var-gated
(`THERAPY_E2E_RESOURCE_ARM` / `THERAPY_E2E_SERVER_CPUS` / `THERAPY_E2E_MIN_RUNQUEUE_WAIT_NS`), so it
never runs in a normal gate — a gate that does not run by default is not a gate. And its output is
serialised evidence (`resource-arm-server.json`) for later analysis, not a pass/fail verdict.
`loaded_arm.py`'s own `Mode` enum — `CALIBRATE`, `CLASSIFY`, `CERTIFY`, `SWEEP` — is the vocabulary
of measurement, not of testing.

The cost of the merge is specific: `_serve_isolated` is the single function every e2e test depends
on, and it currently branches three ways on experiment state before it can start a server. A red in
`make test-e2e` no longer has one meaning.

**Correction to the placement.** `tests/experiments/` was generic advice. In your conventions the
orchestrator already lives in the right place — `tests/scripts/loaded_arm.py` — and it is already
unit-tested (`test_loaded_arm.py`, 895 lines). What is misplaced is only the *fixture-side* half.
So:

```
tests/fixtures/resource_arm.py   # the ~250 lines currently in e2e/conftest.py:394-663
tests/utils/proc_evidence.py     # the /proc + cgroup inspector, as a real module (see below)
tests/scripts/loaded_arm.py      # unchanged
```

`tests/fixtures/resource_arm.py` exposes one autouse-when-requested fixture that wraps the server
lifecycle, and `_serve_isolated` loses all three branches. Register it only from the e2e conftest,
not from the root `pytest_plugins` list.

Separately: the 60-line Python inspector currently embedded as a **string literal** inside
`_read_resource_arm_server_evidence` is invisible to ruff and pyright, in a repo whose whole
premise is that both run in strict mode. Moving it to `tests/utils/proc_evidence.py` and shipping it
via `docker compose exec ... python /app/tests/utils/proc_evidence.py` (the tree is already
bind-mounted read-only at `/app/tests`) makes it lintable, type-checkable, and testable at no cost.
That change is worth doing independently of everything else in F-08.

---

## F-09 — Substantially withdrawn

You are right, and the original finding applied a rule without checking whether its preconditions
held. They do not.

Unit tests buy their value by being coupled to a *stable* unit. On a codebase being restructured
continuously by one developer, that coupling is a liability: every refactor invalidates a body of
tests that were never asserting anything a user could observe. Integration-level tests survive
refactoring precisely because they assert at a boundary that outlives the internals — which is why
the prose-named behavioural tests in this repo read the way they do, and they are right to.
A 52%-integration profile is the *correct* shape for this phase, not a deviation from one.

What survives from F-09, much narrowed:

1. **The `unit` count is uninformative, and that is a measurement bug, not a coverage bug.** Roughly
   two-thirds of the lane (`test_architecture`, `test_metrics_manifest`, `test_e2e_shards`,
   `test_loaded_arm`, `test_evaluation_*`, the six `test_observability_*`) tests the repository and
   its tooling, not the product. Nothing is wrong with those tests — they are among the best in the
   repo. But "199 unit tests" reads as domain coverage and is not, so no one can tell from the
   number whether domain coverage moved. A folder split (`tests/suites/meta/`) fixes the reading
   without moving a single assertion or changing what runs. Cheap, and it makes `verify_lanes`
   diffs mean something.
2. **The real constraint is integration lane wall-clock, and F-05 addresses it directly.** Making
   572 integration tests fast is strictly better than making them fewer.

The recommendation to extract pure decision functions is withdrawn as a testing recommendation. If
that extraction happens it should happen because the *product* wants it, and the unit tests should
follow the design rather than drive it. Roadmap item L8 is deleted.

---

## F-10 — Deeper analysis; the original finding was aimed at the wrong target

Re-examined. The `pipecat` case is much better defended than I credited, and there is a different,
genuinely unguarded case I missed.

### The `pipecat` guards are not a false green

39 `importorskip` calls total; 27 files. For `pipecat`: 21 module-level guards covering **176 test
functions — 31% of the integration lane**. Three independent backstops exist:

1. **Coverage.** `make coverage` runs in-container with `--cov-fail-under=85`. Losing 176 tests
   takes `integrations/pipecat` and `voice` coverage with it; the floor would not survive.
2. **Collection count.** A module-level `importorskip` fires at *collection*, so the module reports
   zero collected tests. `verify_lanes.py` diffs collected counts per lane. A container-side pipecat
   breakage shows up as a large negative delta — which is precisely the rot-detection this tool was
   built for, and it works here.
3. **The `pre-push` hook** refuses to run without the container, with the reason stated in prose.

And `make test-fast` is already named and described as "quick framework-free run on the host slim
venv." The name carries the caveat. My "structurally false green" claim was too strong; withdrawn,
and the rename recommendation with it.

Two residual gaps, both narrow:

- **In-function guards are invisible to backstop 2.** `test_voice_prewarm.py` has 5 and
  `test_memory_lookup_does_not_stall_the_turn.py` has 2. These skip *after* collection, so the
  collected count does not move and `verify_lanes` cannot see them. If module-level is the intended
  pattern — and 21 of 27 files use it — these 7 are the exceptions worth normalising.
- **`verify_lanes` manifests do not record the environment.** `LANES` carries `needs_container`, but
  the written JSON does not record whether the run *was* containerised. A host run and a container
  run diff against each other and produce a spurious ±176 with no way to tell it from a real
  regression. One field (`"environment": "container" | "host"`) plus refusing to diff across
  environments fixes it. This is the actionable half of F-10.

### The unguarded case: `importorskip` on first-party modules

Four sites guard modules that **are always present in a checkout**:

```
tests/suites/unit/test_evaluation_harness.py:11    scripts.observability.evaluate_behavior
tests/suites/unit/test_evaluation_judge.py:12      scripts.observability.judge
tests/suites/unit/test_observability_fixtures.py:19 scripts.observability.canary_scan
tests/suites/integration/test_replay.py:327        scripts.observability.replay_interaction
```

I checked their imports. `evaluate_behavior.py`, `judge.py`, and `canary_scan.py` import **only
stdlib and first-party modules** — there is no third-party dependency that could plausibly be
missing on any platform. `replay_interaction.py` imports only stdlib plus `therapy.observability.*`.

So these guards cannot fire for the reason `importorskip` exists. They can only fire if:

- the `sys.path` insertion in `tests/conftest.py:92` failed (the very failure that file's
  `_find_repo_root` fallback warns about, when the `pyproject.toml` bind mount goes stale), **or**
- the module has a syntax error or a broken import, **or**
- the file was renamed or deleted.

All three are defects, and all three are silently converted into "skipped." Unlike the pipecat case
there is **no backstop**: `scripts/` is not in `--cov=therapy`, so coverage does not notice; the
skip is at collection so the count drops, but a 3-test drop in a 199-test lane is inside the noise
that a real edit produces daily.

This is the actual false-green in the system, and it is small enough to fix in one commit:

```python
# was: pytest.importorskip("scripts.observability.evaluate_behavior")
from scripts.observability.evaluate_behavior import ...   # let ImportError fail the collection
```

A first-party module that fails to import is a broken repository, and the test run should say so.
`importorskip` should be reserved for genuinely optional third-party dependencies — which is exactly
what the other 35 sites (`pipecat`, `PIL.Image`, `pymupdf`, `jiwer`, `fastembed`) correctly use it
for.

**Revised F-10, severity Medium:** replace 4 first-party `importorskip` calls with plain imports;
normalise the 7 in-function pipecat guards to module level; add an `environment` field to the
`verify_lanes` manifest and refuse cross-environment diffs.

---

## F-11 — Per-file feasibility analysis

The four files are not one problem. Two split cheaply, one needs reading, one should be left alone.

---

### `test_pipecat_frames.py` — 2,082 lines, 54 tests. **Split: low risk, do it first.**

The file already carries its own section markers, which are split lines someone else drew:

| Lines | Section | Tests |
| --- | --- | --- |
| 101–203 | `# --- harness ---` | shared setup, no tests |
| 204–658 | T3.1 `TurnRelay` | ~14 |
| 659–784 | T3.2 `PresenceRelay` | ~4 |
| 785–805 | T3.3 `TTFAMonitor` / `BotTextRelay` / `InputAudioProbe` | ~1 |
| 806–1280 | `AssistantVoiceArchiver` | ~13 |
| 1281–1827 | T3.4 `run_bot` assembly | ~14 |
| 1828–2082 | T4 STT boundary | ~8 |

Each section maps to one production component. **Coverage risk: none** — the sections do not share
test state, only the harness block. Mechanics: extract lines 101–203 to a local
`tests/utils/pipecat_frames_harness.py` (or `_harness.py` beside the tests), then move each section
into `test_pipecat_turn_relay.py`, `test_pipecat_presence_relay.py`,
`test_pipecat_voice_archiver.py`, `test_pipecat_run_bot_assembly.py`, `test_pipecat_stt_boundary.py`.
Each keeps the module-level `pytest.importorskip("pipecat")`. Verify with `--collect-only -q` before
and after: the node count must be identical and only the module prefix may change.

---

### `test_pwa.py` — 2,772 lines, 32 tests. **Split: medium risk, highest value — but fix `check_gates.py` first.**

Every test takes `e2e_server` (session-scoped) and does exactly one `goto`. There are no
cross-test dependencies, no shared mutable module state, and 8 helpers with narrow, non-overlapping
scope (`_dispatch_event`/`_install_data_channel_probe`/`_connect_from_the_home_screen`/`_press_the_halo`/
`_turn_phases` serve the connection tests; `_render_long_transcript`/`_render_turns`/`_agent_turn`
serve the rendering tests). **Coverage risk: none.** The file is a bucket that predates the naming
convention, not a cohesive scenario.

Natural clusters, with sizes:

| Proposed module | Tests | Lines | Helpers needed |
| --- | ---: | ---: | --- |
| PWA installability + shell | 1 | 67 | — |
| Connection & turn lifecycle | 6 | ~614 | `_dispatch_event`, `_install_data_channel_probe`, `_connect_from_the_home_screen`, `_press_the_halo`, `_turn_phases` |
| Reconnect / backgrounding / mic permission | 3 | ~436 | (same connection helpers) |
| Navigation & focus chrome | 6 | ~457 | — |
| Transcript rendering & layout | 8 | ~363 | `_render_long_transcript`, `_render_turns`, `_agent_turn` |
| Model workspace | 1 | 267 | — |
| Client telemetry | 3 | ~170 | — |
| Service worker & push | 5 | ~355 | — |

**Two blockers, in order:**

1. `tests/scripts/check_gates.py:27` hardcodes `E2E = ROOT / "tests/suites/e2e/test_pwa.py"` and
   greps it to prove the "covered" gates still have a judging test. Splitting the file silently
   breaks or silently passes that gate. **Fix F-25 first** — have gates name tests by node id or by
   a `@pytest.mark.gate("G-10")` marker resolved through collection.
2. `pytestmark = pytest.mark.skipif(not _HAS_PLAYWRIGHT, ...)` at line 49 must be reproduced in each
   new module (or, better, moved into the e2e conftest as a collection hook so it cannot be
   forgotten).

**The more valuable observation, which the split reveals:** the "transcript rendering & layout"
cluster — sticky composer, scroll container, scroll-into-view, voice player/waveform, language
chips, loading skeletons, search snippets, 2000-node constellation — uses `e2e_server` only to
*serve the static shell*, then drives the DOM and asserts on geometry and rendered output. That is
precisely what the `dom` lane's `load_ui`/`AppHarness` provides (static served from disk, API
stubbed by route), at roughly 1/100th the cost and with no shared session server. Eight tests, ~363
lines, currently paying full e2e price for DOM-lane work — because they were written before the
`dom` lane existed.

Migrating those eight is worth more than the split itself, and it is independently verifiable: if a
migrated test passes under `dom`, it did not need the server.

---

### `test_voice_turn_pipeline.py` — 2,871 lines, 36 tests, 21 helpers. **Split: needs reading first. Defer.**

No section markers, and a 21-helper-to-36-test ratio suggests substantial shared scaffolding whose
coupling I cannot assess without reading the file properly. Splitting blind risks either duplicating
helpers across modules (drift) or extracting a helper module that is really a hidden fixture (state
leaks). Recommendation: **do not split yet.** Do the pipecat-frames split first, learn what the
helper-extraction pattern looks like in practice, then come back. If a split does happen, the 34
`time.sleep` calls in this file (the highest concentration in the repo) should be addressed in the
same pass, since both changes touch the same lines.

---

### `test_backgrounding_while_holding_preserves_an_unsent_partial.py` — 1,766 lines, 10 tests. **Do not split.**

This is the opposite of `test_pwa.py`: 10 tests, ~177 lines each, and two fixtures defined *inside*
the module (`held_silence_page` at 782, `backgrounded_hold` at 1040) that exist only for these
tests. It is one deeply-explored scenario, and its length is depth, not breadth. Splitting means
promoting those fixtures to a shared conftest, which increases coupling to reduce a line count —
a bad trade. The file name states one invariant and the file tests it thoroughly. **Leave it.**

**Revised F-11:** split `test_pipecat_frames.py` (low risk); fix `check_gates.py` then split
`test_pwa.py` and migrate its 8 rendering tests to `dom`; defer `test_voice_turn_pipeline.py`
pending a read; leave `test_backgrounding...` alone.

---

## F-12 — Registry format: markers+folders vs TOML vs Python module

First, a clarification I owe you: **the registry is not a replacement for markers and folders.** The
folder→marker auto-marking in `tests/conftest.py:111-118` is the right mechanism and should stay —
it makes a test's lane a consequence of where it lives, which is unforgeable. What is scattered is
the *metadata about* each lane (where it runs, what it needs, whether it is default-selected, what
its deadline is), which currently lives in the Makefile, `verify_lanes.LANES`,
`run_e2e_shards._MARKER_EXPRESSION`, and prose.

### Option A — status quo: markers + folders + Makefile

**Pros.** Zero new concepts. Markers are pytest-native and directly selectable (`-m dom`). Folders
are self-evident. Nothing to learn.

**Cons.** Lane metadata has no home, so it lands wherever it is first needed and is then copied. The
Makefile is the de-facto registry but is not readable by Python, so `verify_lanes.py` re-declares
`LANES` and `run_e2e_shards.py` re-declares its marker expression. Already drifted:
`_SUITES` omits `topology`, and the Makefile header claims all five lanes are auto-marked by folder,
which is false for topology. Adding a lane is six coordinated edits.

### Option B — `tests/lanes.toml`

**Pros.** Language-agnostic, so a future CI in YAML could read it. Declarative, obviously data.
Trivially diffable.

**Cons.** Needs a parser and a hand-written validator on the Python side. **Invisible to pyright
strict and to ruff** — a typo in a lane name is a runtime `KeyError`, in a repo whose entire quality
posture is static analysis. Cannot express anything conditional (a predicate like "needs the
container only when pipecat is required"). And its one real advantage — non-Python consumers —
is hypothetical while CI is deferred (F-02). Makefile still cannot read it either way, so it does
not even remove the Makefile duplication.

### Option C — `tests/settings/lanes.py`

**Pros.** Type-checked by pyright strict and linted by ruff, like everything else in `tests/`. A
frozen dataclass per lane gives autocomplete, `Literal` types for host/parallelism, and a typo is a
*static* error. Directly importable by `tests/conftest.py`, `verify_lanes.py`, `run_e2e_shards.py`,
and `check_gates.py` with no parsing layer. Can carry callables where a lane needs a predicate. Fits
the existing convention exactly — `tests/utils/type_contracts.py` is already configuration-as-typed-
Python, so this is not a new idea in this repo, it is the established one.

**Cons.** Not readable by the Makefile. Mixes data and code in one file, which some people dislike.
Slight risk of accreting logic.

### Recommendation: **Option C**, `tests/settings/lanes.py`

The deciding argument is your own quality posture. This repo type-checks `src`, `tests`, and
`scripts` under pyright **strict** with `reportUnnecessaryTypeIgnoreComment = "error"`. Choosing a
format that is invisible to that checker for the file that defines what a lane *is* would make the
single most cross-cutting piece of configuration the only unchecked one. TOML's portability
advantage is unrealised while CI is deferred, and if CI arrives later, a 5-line
`python -m tests.settings.lanes --json` emitter converts C into B's format on demand — the reverse
conversion is not possible.

```python
# tests/settings/lanes.py
@dataclass(frozen=True)
class Lane:
    folder: str
    marker: str
    selected_by_default: bool
    host: Literal["container", "host"]
    make_target: str
    browsers: tuple[str, ...] = ()
    deadline_s: float | None = None
    roles: tuple[str, ...] = ()

LANES: Mapping[str, Lane] = {...}
```

The Makefile keeps its targets (it must), but `tests/settings/lanes.py` names them, so
`verify_lanes.py` stops re-declaring them and a lane whose target is renamed fails type-checking
rather than silently reporting "make not found." That closes the specific drift that already
happened.

---

## F-14 — Three marker-grammar alternatives

Current vocabulary, four axes in one flat namespace:

- **lane** — `unit`, `integration`, `e2e`, `dom`, `topology`
- **role** — `topology_selfcheck`, `topology_control`, `topology_app`
- **capability** — `raw_metrics`, `block_service_worker`, `fake_clock`
- **device tier** — `t1`, `t2`

### Grammar A — flat namespace + a validation hook

Keep all 13 names; add rules to `pytest_collection_modifyitems`: exactly one lane marker; role
markers only in their lane and at most one; capability markers validated against a per-lane
allowlist; `t1`/`t2` only with `e2e`.

*Pros:* zero churn, no test edits, no fixture edits. Selection expressions unchanged.
*Cons:* the namespace stays flat, so the next marker still has to invent a prefix convention by
hand. Fixes enforcement without fixing legibility.

### Grammar B — prefixed namespaces

Rename to `lane_*`, `role_*`, `needs_*`, `tier_*`: `lane_dom`, `role_selfcheck`, `needs_fake_clock`,
`tier_t1`. (Dots are not valid in marker names, so prefixes are the only namespacing pytest offers.)

*Pros:* the axis is legible at the call site and in `-m` expressions; `-m "needs_fake_clock"` reads
as a capability query. Adding an axis is obvious.
*Cons:* touches every `pytestmark`, every `get_closest_marker` call in fixtures, and `addopts`.
Verbose. And it buys legibility only — it still does not *enforce* the grammar, so you would end up
implementing A anyway on top of it.

### Grammar C — folder for lane, one parametrised marker for capabilities, small role set

- **Lane:** never a hand-written marker. Folder only, via the existing auto-marking. Extend `_SUITES`
  to include `topology` (currently the sole exception, F-12).
- **Capabilities:** one marker with keyword arguments —
  `@pytest.mark.needs(clock="fake", metrics="raw", service_worker="block")`.
  Fixtures read `marker.kwargs` instead of probing three separate marker names.
- **Roles:** keep as a small explicit set, validated per lane (`topology_selfcheck` etc.), because a
  role genuinely partitions a lane and its failure semantics differ (`selfcheck` voids the others).
- **Tiers:** `t1`/`t2` are really capabilities (`needs(device="chrome-host")`,
  `needs(device="android-emulator")`) and fold into the same marker.

*Pros:* the axes become structurally different things — lane is a *location*, capability is a
*keyword*, role is a *marker*. Adding a capability costs one keyword, not one global marker name,
so `--strict-markers` never has to be edited again. `marker.kwargs` is a typed dict the fixtures can
validate in one place. Fewest total concepts.
*Cons:* capability markers stop being `-m`-selectable. Requires editing the ~12 files that carry
capability markers and the 3 fixtures that read them.

### Recommendation: **Grammar C**, with A's validation hook as the enforcement mechanism

The deciding question is which axis actually grows. Lanes are stable — five in the project's
lifetime, and adding one is a deliberate architectural act. Roles are stable and few. **Capabilities
are the axis that grows**, because every new browser trick, clock trick, or telemetry trick wants
one, and each currently costs a global marker name plus a `pyproject.toml` edit plus a
`--strict-markers` registration. Grammar C makes exactly that axis free.

The second argument is the `-m` cost, which turns out to be near zero here: nothing in the Makefile,
`run_e2e_shards.py`, or `verify_lanes.py` selects on a capability. They select on lanes
(`-m dom`, `-m "e2e and not t2"`). The only capability-like selector is `not t2`, and that is a
device tier which stays selectable if you keep `t1`/`t2` as markers — a reasonable amendment to C
if you would rather not touch `run_e2e_shards.py`.

Grammar B is the one I would rule out: it costs almost as much churn as C and delivers neither
enforcement nor extensibility.

Sequencing: implement A's validation hook first (cheap, immediately useful, catches the topology
auto-marking gap), then migrate capabilities to C's `needs()` marker opportunistically. A is not
throwaway work — it becomes C's enforcement layer.

---

## F-15 — The no-op has a reason. Revised technical proposal.

You are right to push. The `threading.current_thread() is not threading.main_thread()` branch is not
an oversight — `signal.signal()` raises `ValueError: signal only works in main thread of the main
interpreter` off the main thread. Without the guard, `fail_after` would *crash* any test that used
it from a worker thread, turning a diagnostic aid into a new failure mode. The docstring's reasoning
— "a deadline that silently never fires is less misleading than one that fires in the wrong thread"
— is correct: SIGALRM delivery is process-wide and the handler always runs on the main thread, so a
timer armed from a worker would raise `AssertionError` in whatever the main thread happened to be
doing. That is worse than nothing.

**What SIGALRM buys that alternatives do not.** The exception is raised *inside the waiting frame*,
so the traceback points at the line that was stuck. This is the property that makes the failure
message useful, and it is exactly what `test_a_hung_test_says_so_instead_of_hanging.py` pins. The
alternatives lose it:

- `pytest-timeout --timeout-method=signal` — same SIGALRM, same constraint. No gain.
- `pytest-timeout --timeout-method=thread` — dumps all stacks and **kills the whole process**. No
  per-test attribution, and the run ends. Strictly worse for this use case.
- `threading.Timer` + `_thread.interrupt_main()` — raises `KeyboardInterrupt` at an arbitrary
  bytecode boundary, swallowed by any bare `except:`, and carries no message.

**Conclusion: the current design is the right one and should be kept.** I withdraw the "replace it"
recommendation.

Three narrow improvements remain, all small:

**1. Make the no-op loud (3 lines).** Today `fail_after` has exactly one production caller — the
`e2e_test_deadline` autouse fixture, which always runs on the main thread — plus the four calls in
its own unit test. Nothing legitimately calls it off the main thread. So the silent-`yield` branch
guards a case that does not occur, while being the branch that would hide a real regression:

```python
if threading.current_thread() is not threading.main_thread():
    raise RuntimeError(
        f"fail_after({what!r}) was armed off the main thread, where SIGALRM cannot "
        "reach it — the deadline would silently never fire"
    )
```

If some future caller genuinely needs an off-main-thread deadline, it now asks for one explicitly
instead of getting a no-op. Add a fifth case to `test_a_hung_test_says_so_instead_of_hanging.py`
pinning the new behaviour.

**2. Verify the xdist interaction empirically rather than assuming it.** I asserted in the original
report that SIGALRM "blocks parallelisation." That was not verified and may well be wrong — xdist
workers are separate processes, so each has its own main thread. Whether execnet runs the test
callable *on* that main thread is the open question, and it is answerable in one command:

```sh
.venv/bin/python -m pytest tests/suites/unit/test_a_hung_test_says_so_instead_of_hanging.py -n 2
```

The existing test is already the probe. Its first case asserts `pytest.raises(AssertionError)`, so a
no-op makes it **fail** rather than pass — which means this test cannot give a false green about its
own mechanism. Run it before committing to F-05, and let the answer decide whether anything further
is needed.

**3. The real gap is coverage, not mechanism.** Only the `e2e` lane arms a deadline (420 s). The
`integration` lane — 572 tests, real sockets, subprocess servers, 180 `sleep` calls, no per-test
limit — has none. A hung integration test waits forever. Extending the same autouse pattern to
`integration` with a much smaller value (60 s?) is a five-line conftest addition and is worth more
than any change to `deadline.py` itself. The per-lane value belongs in `tests/settings/lanes.py`
(`deadline_s`).

**Revised F-15, severity Low→Medium:** keep the mechanism; make the off-main-thread branch raise;
verify xdist behaviour with the existing test; extend deadlines to the `integration` lane.

---

## F-17 — Tree tailored to the existing conventions

Withdrawing the `support/` proposal. Your five directories already encode a sound rule; what is
missing is the rule *written down* and one new home for constants. Nothing needs renaming.

```
tests/
  settings/    # NEW — configuration-as-typed-Python. Constants and registries only,
               #       no behaviour, no pytest imports.
    paths.py       REPO_ROOT, TESTS_ROOT, DATA_ROOT, SCRATCH_ROOT, STATIC_ROOT   (F-01, F-03)
    ports.py       E2E_PORT_RANGE — the one definition, asserted against compose  (F-16)
    lanes.py       Lane dataclass + LANES mapping                                 (F-12)

  utils/       # EXISTING — importable helpers. Plain modules, unit-testable,
               #            no pytest fixtures. Where shared abstractions live.
    deadline.py  otel.py  manifest_contract.py  type_contracts.py    (existing)
    dom_harness.py     AppHarness + DEFAULT_API + INSTRUMENT_MICROPHONE   (from dom/conftest)  (F-06)
    browser.py         BrowserSpec + launch()                                                  (F-07)
    proc_evidence.py   the /proc + cgroup inspector, de-stringified                            (F-08)
    broad_log.py       capture_broad_log                                                       (F-06)

  fixtures/    # EXISTING — pytest plugins only. Thin wiring over utils/.
    metrics.py  audio.py  push_probe.py  emulator.py    (existing)
    resource_arm.py    the e2e resource-arm fixture, registered only by the e2e lane   (F-08)

  scripts/     # EXISTING — executables. main() -> int, invoked by make.
    run_e2e_shards.py  verify_lanes.py  check_gates.py  check_docs.py  loaded_arm.py
    make_spoken_fixtures.py  e2e_emulator_up.sh  push_probe_server.py
    prune_scratch.py    NEW (F-04)
    verify_*.py         → see F-18

  data/        # EXISTING — corpora. audio/, observability/.

  suites/      # EXISTING — collected tests. conftest.py = fixture wiring only.
    unit/ integration/ dom/ e2e/ topology/
    meta/      NEW — repo/tooling tests moved out of unit/ so the unit count reads true  (F-09)
```

**The rule, one sentence per directory:**

- `settings/` — if it is a constant or a registry, it goes here. No imports from `tests.*` except
  other settings modules.
- `utils/` — if it can be `import`ed and has behaviour, it goes here. No `pytest.fixture`.
- `fixtures/` — if it is a `pytest.fixture` or plugin, it goes here. Should be thin.
- `scripts/` — if it is executed rather than imported, it goes here.
- `data/` — if it is an input corpus, it goes here.
- `suites/` — if it is collected, it goes here. `conftest.py` wires fixtures and defines nothing
  importable.

Two structural consequences worth naming: `dom/conftest.py` drops 832 → ~200 lines and
`e2e/conftest.py` drops 1,004 → ~450, purely by relocation. And the `settings/` → `utils/` →
`fixtures/` → `suites/` dependency direction is acyclic, which is checkable with the AST machinery
already in `test_architecture.py` — the one meta-test I would still argue for, because it is the
same kind of boundary check you already enforce on `src/` and it protects a rule you would otherwise
have to remember.

---

## F-18 — Concrete analysis of all five verifiers

They are not one category. Analysed by what they need and what they assert:

| Script | Runs where | Third-party needs | Server | Determinism | Asserts |
| --- | --- | --- | --- | --- | --- |
| `verify_longitudinal_loop.py` (445) | host (`make` target) | `httpx`, `therapy` | **spawns its own isolated subprocess server** | **deterministic** (`THERAPY_TEST_MODE` stubs the LLM/embedding boundary) | production lifespan, persistence, context assembler, distillation transaction, scheduler, owner APIs |
| `verify_memory_continuity.py` (398) | container (`docker compose exec`) | `aiortc`, `av`, `numpy`, `httpx` | needs a live server | **non-deterministic** — asserts the assistant's reply *references* a fact | session summarisation, continuity via distilled summaries, export/delete round-trip |
| `verify_voice_text_loop.py` (581) | container | `aiortc`, `av`, `numpy`, `kokoro_onnx`, `pipecat` | needs a live server + warm models | **non-deterministic**, and measures TTFA latency | trilingual STT/TTS, code-switch language policy, barge-in, pin/unpin |
| `verify_relay_connectivity.py` (194) | **host or any tailnet machine** | `aiortc`, `av`, `numpy`, `httpx` | needs a live deployment | environment-dependent by design | host↔container ICE, TURN relay path |
| `e2e_emulator_up.sh` (53) | host | Android SDK, adb | — | — | boot/tunnel setup, not a verifier |

### The split

**`verify_longitudinal_loop.py` is not field verification — it is a test in the wrong file format.**
It spawns its own isolated server, runs deterministic under `THERAPY_TEST_MODE`, needs nothing but
`httpx`, and asserts on the app's own behaviour through public APIs. That is architecturally
identical to the `e2e` lane minus the browser, or to `integration` plus a real subprocess. It has a
`make` target, 445 lines of assertions, and no lane counts it.

Recommendation: convert it to `tests/suites/integration/test_longitudinal_self_knowledge_loop.py`,
reusing an extracted `isolated_server` helper. It then inherits per-test deadlines, the autouse
isolation guards, coverage accounting, and `verify_lanes` visibility, and `make check` covers it for
the first time. This is the highest-value item in F-18 and the only one that changes what is gated.

**The other three are genuine field verification** and should stay scripts. Each needs a live
deployment plus real models or real network position, and each asserts on things a hermetic suite
cannot own — model behaviour, wall-clock latency, and the actual host↔container ICE path. Making
them pytest tests would import non-determinism into a gate, which is the failure this repo has
otherwise been careful to avoid.

What they need is not conversion but **uniformity**, because right now they have none:

1. **Only `verify_relay_connectivity.py` has `argparse`.** The other two take no arguments and
   hardcode their target. Give all three the same minimal CLI: `--server URL`, `--json`,
   `--timeout`. `verify_relay_connectivity.py`'s existing flags are the template.
2. **Only `verify_longitudinal_loop.py` has a make target.** `verify_relay_connectivity.py` is
   documented in the README as a raw `python tests/scripts/...` invocation, and the other two only
   inside their own docstrings. Add `make verify-relay`, `make verify-memory`, `make verify-voice`,
   and let each target encode host-vs-container (they differ, and the docstrings are currently the
   only place that says so).
3. **They share a mechanism and duplicate it.** Three of them build a scripted `aiortc` client with
   `MediaStreamTrack` + `AudioFrame` + `Fraction` timing, and three call
   `importlib.metadata.version` for a preflight check. That is the shared abstraction — extract it
   to `tests/utils/scripted_peer.py` and the three shrink substantially.
4. **`RESULTS: list[str]` module globals** accumulate output. A small shared reporter in
   `tests/utils/` (or reuse `scripts/observability/report_io.py`, which already exists for exactly
   this) gives them consistent, machine-readable output — which is what makes `--json` useful.
5. **Register them in `tests/settings/lanes.py`** as a `field` entry with
   `selected_by_default = False` and `host` recorded per script, so `verify_lanes.py` can at least
   *list* them and report when one was last run, even though it cannot collect them. A category
   that no tool knows about is the category that rots.

**Revised F-18:** promote `verify_longitudinal_loop.py` into the `integration` lane; keep the other
three as field verifiers; give them a uniform CLI, make targets, a shared `scripted_peer` helper,
and a registry entry.

---

## Revised roadmap

Reflecting F-02's deferral, F-09's withdrawal, and the narrowed scopes above. Ordered by
dependency; effort is a rough shape, not an estimate.

**Now — small, independent, no prerequisites**

1. F-10: replace the 4 first-party `importorskip` calls with plain imports. *(one commit)*
2. F-15 (1): make `fail_after`'s off-main-thread branch raise; add the fifth case to its test.
3. F-15 (2): run the deadline test under `-n 2` and record the answer. Decides F-05's scope.
4. F-04: `tests/scripts/prune_scratch.py` + `make clean-scratch` + session-start prune.
5. F-08 (partial): de-stringify the `/proc` inspector into `tests/utils/proc_evidence.py`.

**Next — the structural move that unblocks the rest**

6. F-01/F-03/F-16: create `tests/settings/paths.py` and `ports.py`; migrate call sites; add the
   compose-range assertion test.
7. F-06: move `AppHarness` + DOM constants to `tests/utils/dom_harness.py`. Pure relocation, no
   behaviour change, resolves the double-import hazard. *Largest diff, lowest conceptual risk.*
8. F-08: move the resource-arm fixture to `tests/fixtures/resource_arm.py`; strip the three branches
   from `_serve_isolated`.
9. F-13: delete the 69 redundant `pytestmark` declarations. No meta-test.

**Then — depends on the above**

10. F-12: `tests/settings/lanes.py`; point `verify_lanes.py` at it; add `topology` to `_SUITES`.
11. F-10 (residual): `environment` field in the `verify_lanes` manifest; refuse cross-environment
    diffs; normalise the 7 in-function pipecat guards.
12. F-15 (3): per-lane deadlines from `lanes.py`; arm the `integration` lane.
13. F-14: Grammar A validation hook in `pytest_collection_modifyitems`; migrate capabilities to
    `needs()` opportunistically.
14. F-05: xdist on `integration` as an experiment, then `unit`. Gated on step 3's answer.
15. F-07: browser factory, steps 1–3 only (keep the ten names).

**After that**

16. F-25 then F-11: fix `check_gates.py` to resolve by marker/node id, then split
    `test_pipecat_frames.py`, then `test_pwa.py`, then migrate its 8 rendering tests to `dom`.
17. F-18: promote `verify_longitudinal_loop.py`; uniform CLI + make targets + `scripted_peer` for
    the other three.
18. F-09 (residual): `tests/suites/meta/` split so the unit count reads true.
19. F-24: address the 34 sleeps in `test_voice_turn_pipeline.py` when that file is next opened.
20. F-19/F-07 step 4/F-11 (`test_voice_turn_pipeline.py`): as they become worth it.

**Deferred by decision:** F-02 (CI). **Withdrawn:** F-09 (pyramid rebalancing), F-10 (false-green
framing), F-15 (mechanism replacement), original F-17 tree, roadmap item L8.
