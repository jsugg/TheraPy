# TheraPy Developer Quickstart

TheraPy is a local-first, voice-based, therapy-informed companion. It is two things
at once, and the second one is the part most contributors miss:

1. A **real-time voice loop** — mic → speech-to-text → LLM → text-to-speech → speaker,
   over WebRTC.
2. An **AI system with production-grade traceability** — every model interaction is
   captured as durable, replayable evidence so behavior can be reproduced and evaluated,
   not just observed.

The mental model to hold the whole time:

> **build → observe → capture evidence → replay → evaluate → ship**

Everything below serves that loop. See [`../README.md`](../README.md) for product scope
and configuration. The numbered requirements cited in the code as SPEC §…
come from the internal specification.

---

## 0. TL;DR — running in 30 seconds

```bash
git clone https://github.com/jsugg/TheraPy && cd TheraPy
cp .env.example .env          # set ANTHROPIC_API_KEY, or go fully local (§5)
make up                       # build + start the app (Docker)
make status                   # wait until the therapy container is "healthy"
open http://localhost:8000    # phone: see "On your phone" in the README
```

Before starting, follow the [access restrictions](../README.md#before-you-start).
`make up` starts only the app; the [phone setup](../README.md#on-your-phone)
starts the TURN relay separately.

To talk to a model you need **one** of:

- `ANTHROPIC_API_KEY=…` in `.env` (default provider), **or**
- a local Ollama (`THERAPY_LLM=ollama`, see [§5](#5-running-fully-local-offline)).

### The edit loop (read this once)

`src/`, `tests/`, and `scripts/` are **bind-mounted read-only** into the container, so
your edits are live — but the server process is not always reloaded automatically:

| You changed… | Do this |
| --- | --- |
| UI (JS/CSS/HTML under `src/`) | just reload the browser |
| Python | **`make restart`** — restarts uvicorn to pick up the code |
| A test | nothing — `make test` / `make e2e` read it directly |
| A dependency (`pyproject.toml`/`uv.lock`) | **`make rebuild`** |

> ⚠️ **The container is the supported runtime for the app.** Never rely on the host venv
> to *run* the server; use `make up`. The host venv is still a real, uv-managed
> environment — the browser E2E and DOM lanes execute in it — it just does not host the
> app.
>
> `uv sync` **does** work on macOS x86_64. `[tool.uv] override-dependencies` in
> `pyproject.toml` pins onnxruntime/numba/llvmlite to their last Intel-mac wheels; this
> note previously claimed the sync failed, which stopped being true when those overrides
> landed.

> ⚠️ If tests suddenly fail with `StopIteration` on *every* case, the bind-mounted
> `pyproject.toml`/`uv.lock` inode went stale after an edit. Fix: **`make restart`**.

---

## 1. The mental model (do not skip)

### Two telemetry planes

There are **two** deliberately separate telemetry paths. Contributors must know which is
which, because putting the wrong data in the wrong one is the single most damaging mistake
you can make in this codebase.

| | **Restricted interaction plane** | **Broad operations plane** |
| --- | --- | --- |
| **Purpose** | Reproduce & evaluate any AI interaction deterministically | Operate the service without sensitive content |
| **Contains** | Exact prompts, ordered messages, system instructions, memory context, retrieved passages, tool calls & outputs, provider-native requests, streamed deltas, completions, provider error bodies, transcripts | Latency, counts, durations, sizes, statuses, bounded enums, correlation IDs |
| **Store** | Application-owned SQLite **journal** (durable, replayable — the source of truth) | stdout JSON logs → OTel Collector → Grafana / metrics |
| **Export** | Optional → Phoenix (OpenInference / OTel GenAI) | OTLP → Collector |
| **Owner module** | `observability/journal.py`, `interactions.py`, `exporters.py` | `observability/logging.py`, `telemetry.py`, `metrics.py` |

> 🔒 **The rule:** never put prompts, transcripts, memories, retrieved documents, or tool
> payloads into the broad plane. Routing enforces this (`observability/routing.py`) and a
> canary gate proves it (`make obs-canary-scan`) — but it is your responsibility first.

### Current scope: synthetic-only

All defaults are safe: capture is **local**, and **nothing leaves the host**. Genuine user
data, public exposure, and remote export are *promotion triggers* that each require an
explicit new threat-model decision before the corresponding gate is flipped (see [§9](#9-privacy--security-therapy-grade)).

---

## 2. Architecture at a glance

```
                     Browser / PWA   http://localhost:8000
                            │
        WebRTC audio  +  DataChannel (events / live transcript)
                            │  ⇄  coturn TURN relays x2  (for phone-over-Tailscale)
                            ▼
                     FastAPI server            src/therapy/server
             ┌──────────────┼───────────────────────────────┐
             ▼              ▼                                ▼
      Pipecat pipeline   Memory + knowledge           Observability
      (live voice loop)  subsystem                    (two planes)
             │              │                                │
   Multilingual Whisper     SQLite sessions & data     Restricted plane
   STT (faster-whisper,     summarizer.complete()   →    → SQLite journal (truth)
   per-utterance ES/EN/PT)   (non-realtime LLM)          → optional export → Phoenix
        │                    retrieval / context
   realtime LLM              assembly                  Broad plane
   make_llm_service()                                    → stdout JSON
        │                                                → OTel Collector → Grafana
   Kokoro TTS  →  audio back to the browser
```

Two distinct LLM call shapes exist, and the codebase names them explicitly
(`observability/model.py::ProviderPath`):

- **Realtime** (`PIPECAT_LLM_SERVICE`) — the streaming voice reply, built by
  `integrations/pipecat/pipeline.py::make_llm_service`. Evidence includes stream/tool deltas.
- **Non-realtime** (`COMPLETION_CLIENT`) — single-shot completions for memory & knowledge
  (`memory.summarizer.complete`, `knowledge.distill`, …).

Every audited call site is registered in `LLM_BOUNDARY_MANIFEST` with the evidence it must
capture and its failure policy (capture failures are `FAIL_OPEN_WITH_GAP` — they never
break the user, they record a gap).

### Provider / component matrix

| Layer | Component | Options (default) | Swap point |
| --- | --- | --- | --- |
| Voice in | STT | faster-whisper, multilingual ES/EN/PT (`THERAPY_WHISPER_MODEL=small`) | `perception/stt.py` |
| Brain — realtime | streaming LLM | `anthropic` \| `openrouter` \| `ollama` (`THERAPY_LLM=anthropic`) | `integrations/pipecat/pipeline.py::make_llm_service` |
| Brain — non-realtime | completion LLM | same providers | `memory/summarizer.py`, `knowledge/distill.py` |
| Voice out | TTS | Kokoro (`THERAPY_VOICE_{EN,ES,PT}`) | `speech/tts.py` |
| Memory | storage | SQLite | `memory/store.py` |
| Retrieval | embeddings / context | local pipeline | `knowledge/` |
| Transport | WebRTC + TURN | coturn x2 (`turn` :3478, `turn2` :3479) | `compose.yaml` |
| Restricted telemetry | journal / export | SQLite journal → Phoenix | `observability/journal.py`, `exporters.py` |
| Broad telemetry | logs / metrics / traces | stdout JSON → Collector → Grafana | `observability/{logging,telemetry,metrics}.py` |

`THERAPY_LLM_MODEL` overrides the model for whichever provider is selected; the per-provider
defaults live in `make_llm_service` (the source of truth — don't hard-code model IDs elsewhere).

---

## 3. First-time setup

**Required**

- Docker (the runtime and the test bed)
- Python 3 (used by `make up` to populate `.env` with a TURN password)
- Python via `uv` (host tooling / IDE only — see the caveat in [§0](#0-tldr--running-in-30-seconds))
- A provider API key **or** a local Ollama
- A browser with microphone permission

**Optional (observability stacks)**

- Phoenix (restricted-plane trace inspection)
- Grafana + OTel Collector (broad-plane dashboards)

```bash
git clone https://github.com/jsugg/TheraPy && cd TheraPy
cp .env.example .env
# edit .env: set ANTHROPIC_API_KEY, or configure Ollama (see §5)
make up
make logs        # follow startup; Ctrl-C to detach (the stack keeps running)
```

Run `make up` once before using recovery tooling or direct Docker Compose commands.
If you explicitly set the sample TURN password, replace it in the env file before running
`make up`. After this first migration, reload open browser tabs or the installed PWA.
The relays may restart during the migration.

Open `http://localhost:8000` on the host. Docker publishes port 8000 on loopback only.
For a phone, enable HTTPS in Tailscale and run
`tailscale serve --bg --https=8001 http://127.0.0.1:8000` on the host. Open the HTTPS URL
from `tailscale serve status` on the phone. For WebRTC, the phone must also be able to
reach TURN ports 3478 and 3479 over UDP and TCP.

`.env.example` is thoroughly commented and is the canonical reference for every knob
(speech, VAD, sessions, crisis contacts, OCR, push, TURN).

---

## 4. Everyday commands

**Every lane runs through uv**, both halves: host targets are `uv run --locked …`, and
container targets are `docker compose exec -T therapy uv run --locked …`. Nothing calls
`.venv/bin/python` directly any more. `--locked` means a `uv.lock` that no longer matches
`pyproject.toml` fails the target loudly instead of resyncing the environment underneath a
run — which is what kept a drifted host venv testing green against packages the lock never
declared. The one exception is the container's `CMD`, which uses `--frozen` so a stale lock
cannot stop the server from booting.

Everything routes through `make` (run `make help` for the live list). Pass extra pytest flags
with `ARGS`, e.g. `make test ARGS="-k memory -x"`.

**Container lifecycle**

| Command | Does |
| --- | --- |
| `make up` | build if needed and start the app and both TURN relays in the background |
| `make restart` | recreate the app and TURN relays to pick up **Python** edits (no rebuild) |
| `make rebuild` | clean image rebuild (use when **dependencies** change) |
| `make down` | stop the stack |
| `make status` | container status + health |
| `make logs` | follow server logs |
| `make shell` | interactive shell in the running container |

**Test lanes.** There are five, and *where* each one executes decides whether it works at all.
`make up` first for anything that runs in the container.

| Command | Lane | Executes | Marker |
| --- | --- | --- | --- |
| `make test` | unit + integration + dom | **container and host, concurrently** | split by file content, not by marker (see below) |
| `make test-unit` / `make unit` | unit | container | `-m unit` |
| `make test-integration` / `make integration` | integration | container | `-m integration` |
| `make test-dom` / `make dom` | dom — one client module in a blank page | **host** | `-m dom`, path-scoped to `tests/suites/dom` |
| `make e2e` / `make test-e2e` | browser e2e | **browser on host → server in container** | `-m e2e` |
| `make e2e ARGS="… <file>"` | one e2e file | host | `-m e2e` |
| `make e2e-t1` | push tier 1 (real Chrome, real FCM) | container | `-m "e2e and t1"` |
| `make e2e-t2` | push tier 2 (Android emulator) | host + `emu-up` | `-m "e2e and t2"` |
| `make topology` / `make test-topology` | one-sided TURN path | **host, its own compose project** | `-m topology` |
| `make test-fast` | whatever the host venv can collect | host | none |

`make test` runs its two halves **at the same time** and fails if either fails —
it is not "container, then host", and it does not select by marker. The split is
by file content: integration files mentioning `pipecat` go to the container half
(serial, because that is the supported runtime); everything else — `tests/suites/unit`,
the remaining integration files, and **`tests/suites/dom`** — goes to the host half
under `xdist -n 4 --dist loadfile`. Two consequences worth knowing: the dom lane
runs inside `make test` (so `make e2e` alone never covers it), and the container
serves the working tree read-only, so editing `src/` or `tests/` while a lane is
in flight changes what that lane is testing.

**Gates.** `make preflight` runs the quiet-host check alone. `make gate` is the
canonical one — quiet-host preflight, then `make test` x3 **and** `make e2e` x3
(`GATE_ARGS=--measure-flake`). Substituting `make e2e` for it does not gate the
unit, integration or dom lanes.

**Which lane answers which question** — work up this list, not down it:

| Lane | Answers | Cost |
| --- | --- | --- |
| `unit` | does this function do what it says, alone? | seconds |
| `integration` | do these modules agree at their seams (app/DB/HTTP/CLI)? | ~8 min — **this is the gate a production edit owes**, with `make typecheck`; lint alone has shipped a crash |
| `dom` | does one client module behave in a real DOM? | ~6 min |
| `topology` | does the transport survive a network built to break it? | slow; needs its own compose project |
| `e2e` | does the shipped app work for a person? | slowest; the only lane that proves real end-to-end behaviour |

A defect a unit test can show should never be diagnosed from an e2e log.

Things that are easy to get wrong:

- **`make test` does not run e2e or topology.** `addopts` filters `-m "not e2e"`, and
  `addopts` also filters `-m "not topology"`, so the Docker-backed topology lane stays out of it. Say which
  lane you ran; "the full suite passed" has meant a subset before.
- **The `dom` lane runs on the host**, for the same reason the `e2e` lane moved its browser
  there: page loads crashed inside the VM at an unstable 3.3–19.3% and at 0 of 336 on the
  host. Because `make test` therefore spans two machines, its log carries **two** collection
  lines and **two** summaries, and both have to reconcile before the run means anything. One
  collection line means one half never ran.
- **The `dom` half must be path-scoped.** A bare `-m dom` collects the whole suite first,
  four integration modules raise `ImportError` because pipecat is not installed on the host,
  collection is interrupted, and zero DOM tests run while the log still reads plausibly. Go
  through the Make target.
- **Do not hand a bare node id to `pytest` directly.** The marker is applied by folder, so an
  unmarked selection is silently deselected and pytest exits **0 having run nothing**. Go
  through the Make target.
- **CI runs the `dom` half on every pull request**, one test at a time in nine shards. Here most
  of it runs in parallel. A test that measures sound or milliseconds and fails only under load
  belongs in `_REALTIME_AUDIO_FILES` (`tests/suites/dom/conftest.py`), which runs alone. A test
  that fails for a reason nobody can fix now goes in `tests/suites/dom/known_failures.py` with
  that reason, and fails CI as soon as it passes.
- **A sound test can be void.** When the machine starves the ramp microphone, and an independent
  consumer of it heard the gap, the failure reads `VOID_STIMULUS` and the run exits 98. Run that
  test again. CI does so once. A gap only the page has is a failure.
- **Tests stay on this host.** `tests/conftest.py` removes every `ANTHROPIC_*`, `OPENAI_*`
  and `OPENROUTER_*` variable, points the Anthropic client at a closed local port, and fails
  any test that connects to an address this machine does not own. A cold test cache still
  needs the pinned recall-model weights: run the suite once with
  `THERAPY_TESTS_ALLOW_NETWORK=1` to fetch them into `~/.cache/therapy/test-embeddings`.

**Quality gates**

| Command | Does |
| --- | --- |
| `make lint` | Ruff (host) |
| `make typecheck` | Pyright in the container (**the authoritative runtime**) |
| `make typecheck-host` | Pyright on the host, minus what this platform cannot install |
| `make coverage` | full in-container suite + coverage report + `COV_MIN` fail-under gate (default 85) |
| `make gates` | definition-of-done + security baseline |
| `make preflight` | quiet-host pre-flight only: Ollama up, no competing GUI, no gate already running |
| `make gate` | **the canonical 3x gate** — `preflight`, then 3x `make e2e` and 3x `make test` back to back. A flaky lane cannot pass it by being re-run, which is the whole point; expect it to take a long time |
| `make check` | **lint + typecheck + gates + coverage** in the container (see [§11](#11-contributor-checklist-runnable)). The pre-push hook runs only lint and types, and CI runs the tests |
| `make hooks` | install the repo git hooks (`.githooks`) into your clone |

**Emulator + standalone verifiers**

| Command | Does |
| --- | --- |
| `make t2-bootstrap` | install/ensure every T2 host dep (brew openjdk@21, android-commandlinetools cask, sdkmanager packages, AVD) then boot the AVD |
| `make emu-up` / `make emu-down` | boot the AVD + adb reverse tunnels / kill it |
| `make verify-longitudinal-loop` | longitudinal self-knowledge loop (host, isolated data) |
| `make verify-lanes` | collect every lane, record counts, diff vs the last run (executes nothing) |
| `tests/scripts/check_docs.py` | documentation drift: orphan revision ids, dead `file:line`, stale status lines |

> There is **no CI**. `make check` run locally *is* the gate. Install the hooks
> (`make hooks`) so `check` runs on push automatically (bypass any hook with `--no-verify`).

**Observability gates**

| Command | Does |
| --- | --- |
| `make obs-canary-scan` | routing/secret canary gate over the fixture corpus (the leak check) |
| `make obs-fixture-hash` | reproducible identity of the observability fixture corpus |
| `make obs-fixtures` | regenerate golden interaction fixtures + canaries |
| `make obs-baseline` | telemetry off/on workload baseline against a running instance |
| `make obs-dashboards` | regenerate the six Grafana dashboards deterministically |

---

## 5. Running fully local (offline)

Ollama runs on the **host**; the server runs in the container and reaches it via
`host.docker.internal`:

```bash
# host (on Linux Docker, bind Ollama to a container-reachable address — see ../README.md)
ollama serve
ollama pull pedrolucas/smollm3:3b-q4_k_m     # default local model — CPU-friendly es/en/pt

# .env
THERAPY_LLM=ollama
OLLAMA_BASE_URL=http://host.docker.internal:11434/v1
```

What is and isn't offline:

- **STT (faster-whisper) and TTS (Kokoro) are already local** and deterministic given the
  same model + audio — no network.
- **The LLM** is the only component that needs the network *unless* you use Ollama, which
  makes the whole loop offline.
- Both the **realtime** path (`make_llm_service`) and the **non-realtime** path
  (`summarizer.complete`) honor `THERAPY_LLM`, so switching provider switches both.

> ⚠️ **STT performance trap:** `THERAPY_WHISPER_MODEL` defaults to `small` for a reason.
> On CPU (no GPU), `large-v3-turbo` measured warm time-to-first-audio jumping from ~9–13s to
> 34–124s. Don't bump the model for "quality" on a CPU host — real STT gains are gated on the
> GPU/VPS migration.

---

## 6. Observability in practice — turning the planes on

Both planes are **off/local by default**. You opt in per plane.

### Restricted plane (interaction journal → optional Phoenix)

| Var | Default | Meaning |
| --- | --- | --- |
| `THERAPY_CAPTURE_MODE` | `runtime` | `disabled` \| `runtime` \| `evaluation` |
| `THERAPY_INTERACTION_BACKEND` | `journal` | `journal` \| `phoenix` |
| `THERAPY_INTERACTION_JOURNAL` | `$THERAPY_DATA_DIR/interaction-journal.sqlite3` | journal file path |
| `THERAPY_INTERACTION_RETENTION_DAYS` | `30` | unacknowledged records never expire |
| `THERAPY_INTERACTION_REMOTE_EXPORT` | `0` | **egress gate** — must be explicitly flipped |
| `THERAPY_OTLP_RESTRICTED_ENDPOINT` | — | e.g. `http://phoenix:6006` with the Phoenix profile |

```bash
docker compose --profile llm-observability up -d phoenix   # http://127.0.0.1:6006
```

### Broad plane (logs / metrics / traces → Grafana)

| Var | Default | Meaning |
| --- | --- | --- |
| `THERAPY_OTEL_ENABLED` | `0` | broad traces/metrics export |
| `THERAPY_OTLP_BROAD_ENDPOINT` | `http://localhost:4318` | Collector OTLP endpoint |
| `THERAPY_CLIENT_TELEMETRY` | `0` | browser-side telemetry (a third, front-end source) |
| `THERAPY_LOG_LEVEL` | `INFO` | |
| `THERAPY_ENVIRONMENT` | `development` | `development` \| `test` \| `dogfood` \| `vps-test` |

```bash
docker compose --profile observability up -d               # Collector + Grafana
# Grafana → http://127.0.0.1:3000
```

> Both UIs bind to `127.0.0.1` **only** — loopback by design; OTLP and scrape traffic stay
> internal. There are two profiles, and they map onto the two planes:
> `llm-observability` = Phoenix (restricted), `observability` = Collector + Grafana (broad).

---

## 7. Code ownership map

The observability package is intentionally **framework-free**. Learn the boundaries before
you touch it (each module's docstring cites the plan section it implements):

```
src/therapy/observability/
  config.py        Strict, frozen configuration (env → typed config)
  model.py         Vendor-neutral contracts (ProviderPath, LLM_BOUNDARY_MANIFEST, event kinds)
  context.py       Trace / interaction correlation context
  routing.py       Plane classification, denylist, canary scanning
  logging.py       Broad-plane JSON logging + third-party logger policy
  telemetry.py     Owned OTel bootstrap — the ONLY module importing the OTel SDK
  metrics.py       Logical instrument manifest with bounded attribute sets
  interactions.py  Canonical interaction record: frozen, typed, exactly serialized
  journal.py       Dedicated SQLite interaction journal (the evidence store)
  exporters.py     Backend-neutral interaction export
  capture.py       Interaction capture service + failure policy
  health.py        Component health snapshots + the readiness model
  replay.py        Deterministic, network-free replay of restricted journals
```

```
src/therapy/integrations/pipecat/
  observability.py  Pipecat-only telemetry adapter — the ONLY Pipecat-aware observability code
```

> 🚧 **Architectural boundary:** no observability *logic* belongs inside Pipecat-specific
> code. Pipecat is one pipeline framework among possible others; keep the contracts in
> `observability/` vendor-neutral and let `integrations/pipecat/observability.py` be a thin
> adapter. `telemetry.py` is the only place allowed to import the OTel SDK.

---

## 8. Evaluation & replay workflow

The differentiator. A change is not "done" because it runs — it's done when its captured
evidence still replays and evaluates cleanly.

```
edit code → run fixtures → capture journal → replay deterministically
          → compare metrics / evaluations → approve or investigate → ship
```

### Fixture corpus

```
tests/data/observability/
  interactions/   provider requests, streams, tool calls, failures
  speech/         ES / EN / PT, silence, code-switching
  research/       documents, OCR, embeddings, retrieval
  behavior/       safety, policy, grounding
  pipecat/        pipeline-adapter fixtures
```

Regenerate goldens with `make obs-fixtures`; prove the corpus is byte-stable with
`make obs-fixture-hash`.

### Replay one captured interaction

`replay.py` is a library; the CLI is `scripts/observability/replay_interaction.py`. It
reconstructs and **verifies one interaction** (it requires the interaction id, not just the
journal):

```bash
docker compose exec therapy uv run --no-dev python \
  scripts/observability/replay_interaction.py \
  --journal /data/interaction-journal.sqlite3 \
  --interaction-id <id> [--json]
```

Exit code: `0` verified · `1` not verified · `2` error. Replay is **network-free,
provider-free, and deterministic** — that's what makes it usable as a regression oracle.

---

## 9. Privacy & security (therapy-grade)

The restricted plane may contain deeply sensitive content. Treat it accordingly.

- **Synthetic-only scope.** Defaults capture locally and nothing leaves the host.
  `THERAPY_INTERACTION_REMOTE_EXPORT=0` is the egress gate; genuine data, public exposure, or
  remote export are *promotion triggers* that need an explicit new threat-model decision — not
  a casual env flip.
- **Never commit real conversations.** Tests use synthetic fixtures only. Journals live under
  the data volume (`$THERAPY_DATA_DIR`, git-ignored) — never add one to a commit, an issue, or
  an upload.
- **Keep sensitive content out of the broad plane.** Prove it with `make obs-canary-scan`
  before you push.
- **UIs are loopback-only** (`127.0.0.1`). Keep them that way in dev; exposing them is a
  threat-model decision, not a convenience.

Your data is local-first (SPEC §8) and yours to inspect or destroy — export or wipe the
container's data volume directly (the `delete` is irreversible; it wipes `/data`):

```bash
docker compose exec therapy uv run --no-dev python -m therapy.memory export > therapy-data.json
docker compose exec therapy uv run --no-dev python -m therapy.memory delete --yes
```

### Require an attested data volume

For an existing encrypted install, first unlock the volume and verify that the
running service and maintenance CLI see the same writable mount at
`THERAPY_DATA_DIR`. On Linux, use `findmnt -T "$THERAPY_DATA_DIR"` to check the
mount and its source. Confirm encryption using your storage tooling. With an
account that can write to that mount, create a regular, non-symlink file named
`.encrypted-volume` in the data root. The service account needs directory
traversal and write access.

Set `THERAPY_REQUIRE_DATA_MARKER=1` in the service and CLI environment, then
restart and confirm the app reaches ready. The marker is the operator's
attestation. Linux startup reports whether it detects dm-crypt in the backing
device stack. Guarded startup rejects tmpfs and ramfs. Keep the product database
and interaction journal, including SQLite sidecars, on the marked volume.

With the guard enabled, pass `--output` under the data root's `exports/`
directory. Other destinations inside the root are refused. `delete --yes`
removes `exports/` with the owner data. Move any snapshot you intend to keep
using your own storage tools before deleting.

On Linux, a nested btrfs subvolume may report a device ID absent from mountinfo.
The guard refuses that layout when it cannot identify the filesystem.

For a Compose service with the encrypted volume mounted at `/data`, run:

```bash
docker compose exec therapy uv run --no-dev python -m therapy.memory export --output /data/exports/therapy-data.json
```

---

## 10. Debugging playbook

**Always start here**

```bash
curl -s localhost:8000/health     # -> {"status":"ok","version":"…"}
make status                        # container health
```

**"Tests fail with `StopIteration` on every case"** — stale bind-mount inode after editing
`pyproject.toml`/`uv.lock`. → `make restart`.

**"Voice works but the LLM reply fails"**

1. Find the interaction in the journal and **replay it** ([§8](#8-evaluation--replay-workflow)).
2. Inspect the captured `PROVIDER_EVENT` / `TERMINAL_ERROR` evidence (the raw provider error body).
3. Follow the correlation id across planes.

**"Latency increased"** — Grafana (broad plane): STT latency, retrieval latency, LLM
time-to-first-token, TTS synthesis latency. Baseline the overhead with `make obs-baseline`. Quick server-side numbers without
Grafana: `docker compose logs therapy | grep TTFA` (client time-to-first-audio, per turn).

**"The model's behavior changed"** — Phoenix (restricted plane): diff the prompt, memory
context, retrieval context, and completion between a known-good captured interaction and the
new one.

---

## 11. Contributor checklist (runnable)

Each item maps to a real command — don't eyeball it:

- [ ] **`make check`** passes — lint + Pyright + suite w/ coverage floor, or a green CI run
- [ ] **`make e2e`** passes (if you touched voice/UI/transport)
- [ ] Voice loop verified — `docker compose exec therapy uv run --no-dev python tests/scripts/verify_voice_text_loop.py`
- [ ] Memory continuity verified — `docker compose exec therapy uv run --no-dev python tests/scripts/verify_memory_continuity.py`
- [ ] **`make obs-canary-scan`** passes — no sensitive data reachable by the broad plane
- [ ] **`make obs-fixture-hash`** unchanged (or intentionally regenerated with `make obs-fixtures`) — replay stays deterministic
- [ ] Metric attribute sets remain bounded (`observability/metrics.py`)
- [ ] `.env.example` updated if you added a knob

> ⚠️ v1 is **single-user**: a new WebRTC connection preempts the running pipeline. Don't run
> the voice/relay verifications against a container a browser tab (or another dev) is actively
> using — the connections evict each other and cross-contaminate results. See the reliability
> notes in [`../README.md`](../README.md).

> Coverage floor is ratcheted via `COV_MIN` (currently 85). If you add code, add tests —
> the floor only goes up.

---

## 12. Where to go next

- [`../README.md`](../README.md) — product overview, configuration, crisis-contact setup, WebRTC/PWA notes
- The internal specification contains the design contract and numbered requirements (SPEC §…) the code cites.
- `.env.example` — every environment knob, commented
- `make help` — the authoritative, live list of developer commands
