# TheraPy dev tasks. Run `make` (or `make help`) to list targets.
#
# Source (incl. the PWA static assets), tests, and scripts are bind-mounted into
# the container, so UI/code/test/script edits are live — no image rebuild needed
# except when dependencies change (then `make rebuild`).
#
#   UI edit (JS/CSS/HTML) → just reload the browser
#   Python edit           → `make restart`
#   Test edit             → `make test` / `make test-e2e`  (pytest reads it directly)
#
# Tests live under tests/suites/{unit,integration,dom,e2e,meta,topology} and are
# auto-marked by folder (tests/conftest.py::_SUITES). `e2e` and `topology` are
# opt-in; the rest run under `make test`. Select any subset with ARGS, e.g.:
#   make test ARGS="-k memory -x"  make test-e2e ARGS="-k hold"  make test-unit

COMPOSE := docker compose
SVC     := therapy
EXEC    := python3 tests/scripts/compose_test_env.py $(COMPOSE) exec -T $(SVC)
RUN     := $(EXEC) uv run --locked
# The host lane runs through uv rather than `.venv/bin` directly, so every
# invocation re-checks the environment against uv.lock instead of trusting
# whatever the venv happens to hold -- a drifted venv otherwise tests green
# against packages the lock never declared. `--locked` makes that drift a loud
# failure instead of a silent resync: pyproject.toml and uv.lock are mounted
# read-only into the container, and a resync landing between gate run 1 and
# run 3 would mean the three runs did not measure the same code.
UVRUN   := uv run --locked
PY      := $(UVRUN) python
ARGS    ?=
N       ?= 120
# Coverage floor for `make coverage` / `make check`; ratchet upward as gaps close.
COV_MIN ?= 85

.DEFAULT_GOAL := help

.PHONY: help
help: ## List available targets
	@grep -hE '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) \
		| sort \
		| awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-30s\033[0m %s\n", $$1, $$2}'

# ---- Container lifecycle ----------------------------------------------------

.PHONY: up
up: ## Build if needed + (re)start the stack in the background
	@python3 scripts/ensure_turn_password.py up $(SVC) $(COMPOSE)

.PHONY: rebuild
rebuild: ## Force a clean image rebuild (use when dependencies change)
	@python3 scripts/ensure_turn_password.py rebuild $(SVC) $(COMPOSE)

.PHONY: restart
restart: ## Recreate the app and TURN relays to pick up Python edits (no rebuild)
	@python3 scripts/ensure_turn_password.py restart $(SVC) $(COMPOSE)

.PHONY: down
down: ## Stop the stack
	$(COMPOSE) down

.PHONY: status
status: ## Show container status + health
	$(COMPOSE) ps

.PHONY: logs
logs: ## Follow the server logs
	$(COMPOSE) logs -f $(SVC)

.PHONY: shell
shell: ## Open an interactive shell in the running container
	$(COMPOSE) exec $(SVC) bash

# ---- Tests & quality --------------------------------------------------------
# ARGS passes extra pytest flags: `make test ARGS="-k memory"`, `make test-e2e ARGS="-k hold"`.

.PHONY: clean-scratch
clean-scratch: ## Remove stale, uncited E2E scratch entries
	$(PY) tests/scripts/prune_e2e_evidence.py --apply

# The two halves run ONE AFTER THE OTHER, not together. Started concurrently on
# 8 physical cores they contend: concurrent container and host halves once
# stretched the container half 215s -> 617s and expired wall-clock budgets.
# Within the container, two files run exclusively first because they assert
# wall-clock budgets and a CPU ratio. The remainder uses only -n 2: the container
# has a 5 GiB cap, and each worker also runs multithreaded native inference.
.PHONY: test
# Sample-exact real-time audio dom files run serially BEFORE the parallel host
# lane: under `-n 4` Chromium's cross-context MediaStream path pads 10 ms of
# silence often enough to fail about half the runs, and run right after it the
# serial pass still caught its aftermath (2 of ~10 gates, load1 7-14). See
# `_REALTIME_AUDIO_FILES` in tests/suites/dom/conftest.py. A command-line -m
# replaces addopts' marker expression, so each pass carries the whole of it.
HOST_PARALLEL_MARKERS := not e2e and not topology and not ac1_native_campaign and not realtime_audio and not real_device and not stt_parity
REALTIME_AUDIO_MARKERS := dom and realtime_audio and not ac1_native_campaign and not real_device

test: ## Exclusive then parallel container integration, then host suite
# The pipecat integration runs in the container because that is the supported
# runtime, while DOM is unstable there. Not because the host lacks the stack —
# it has it, at deliberately older pinned versions (see `[tool.uv]` in
# pyproject.toml), which is exactly why its answers are not the ones to trust.
# Which integration files that is, is derived by tests/scripts/verify_lanes.py from
# the imports each file actually makes -- not from the word "pipecat" appearing
# anywhere in it. The word is not the dependency: test_hostwatch.py fabricates fake
# pipecat modules to prove the code runs WITHOUT the package, and a substring match
# read that as a dependency and put 65 tests on the container half. One source for the
# split, so it cannot drift from what `make verify-lanes` reports.
# Retain separate logs/statuses, and fail if either half fails.
# Each half reads PASS (pytest exit 0), VOID (98: its only failures were certified
# voids, spec ruling 2026-11-08 (3)) or FAIL (anything else). A FAIL in either half
# wins and exits 1; otherwise a VOID exits 98, never green.
# ARGS is for pytest options/selectors, not file paths.
	@$(PY) tests/scripts/launch_context.py
	@container=NOT_STARTED; host=NOT_STARTED; failed=0; voided=0; \
	if ! $(EXEC) true >/dev/null 2>&1; then \
	  echo "=== make test: container '$(SVC)' unreachable -- NEITHER half ran ==="; \
	  exit 1; \
	fi; \
	CONTAINER_LOG=$$(mktemp "$${TMPDIR:-/tmp}/therapy-test-container.XXXXXX"); \
	HOST_LOG=$$(mktemp "$${TMPDIR:-/tmp}/therapy-test-host.XXXXXX"); \
	split_rc=0; \
	CONTAINER_EXCLUSIVE=$$($(PY) tests/scripts/verify_lanes.py --print-partition container-exclusive) || split_rc=1; \
	CONTAINER_PARALLEL=$$($(PY) tests/scripts/verify_lanes.py --print-partition container-parallel) || split_rc=1; \
	HOST_HALF=$$($(PY) tests/scripts/verify_lanes.py --print-partition host) || split_rc=1; \
	if [ $$split_rc -ne 0 ] || [ -z "$$CONTAINER_EXCLUSIVE" ] || [ -z "$$CONTAINER_PARALLEL" ] || [ -z "$$HOST_HALF" ]; then \
	  echo "=== make test: integration partition unreadable or empty -- NEITHER half ran ==="; \
	  exit 1; \
	fi; \
	EXCLUSIVE_FILES=$$(printf '%s\n' "$$CONTAINER_EXCLUSIVE" | sed 's|^|/app/|' | tr '\n' ' '); \
	PIPECAT_FILES=$$(printf '%s\n' "$$CONTAINER_PARALLEL" | sed 's|^|/app/|' | tr '\n' ' '); \
	NON_PIPECAT_FILES=$$(printf '%s\n' "$$HOST_HALF" | tr '\n' ' '); \
	container=PASS; host=PASS; rc=0; \
	echo "=== make test: container half (pipecat integration, exclusive then xdist), ARGS=[$(ARGS)] ==="; \
	echo "=== make test: container exclusive files (serial, first), ARGS=[$(ARGS)] ===" >$$CONTAINER_LOG; \
	exclusive_rc=0; \
	$(RUN) python -m pytest $$EXCLUSIVE_FILES -n 0 --lane=container-exclusive -p no:cacheprovider $(ARGS) >>$$CONTAINER_LOG 2>&1 || exclusive_rc=$$?; \
	if [ $$exclusive_rc -lt 128 ]; then \
	  echo "=== make test: container parallel files (xdist -n 2), ARGS=[$(ARGS)] ===" >>$$CONTAINER_LOG; \
	  $(RUN) python -m pytest $$PIPECAT_FILES -n 2 --dist loadfile --max-worker-restart=0 --lane=container-parallel -p no:cacheprovider $(ARGS) >>$$CONTAINER_LOG 2>&1 || rc=$$?; \
	fi; \
	if [ $$exclusive_rc -ge 128 ]; then rc=$$exclusive_rc; fi; \
	if [ $$rc -ge 128 ]; then \
	  echo "=== container output ==="; cat $$CONTAINER_LOG; \
	  rm -f $$CONTAINER_LOG $$HOST_LOG; \
	  echo "=== make test: container half took signal $$rc ==="; \
	  exit $$rc; \
	elif { [ $$rc -ne 0 ] && [ $$rc -ne 98 ]; } || { [ $$exclusive_rc -ne 0 ] && [ $$exclusive_rc -ne 98 ]; }; then container=FAIL; failed=1; \
	elif [ $$rc -eq 98 ] || [ $$exclusive_rc -eq 98 ]; then container=VOID; voided=1; fi; \
	unset rc; rc=0; \
	echo "=== make test: host half (unit + non-pipecat integration + dom, xdist), ARGS=[$(ARGS)] ==="; \
	echo "=== make test: host realtime-audio dom files (serial, first), ARGS=[$(ARGS)] ===" >$$HOST_LOG; \
	rt_rc=0; \
	$(PY) -m pytest tests/suites/dom -m "$(REALTIME_AUDIO_MARKERS)" -p no:cacheprovider $(ARGS) >>$$HOST_LOG 2>&1 || rt_rc=$$?; \
	if [ $$rt_rc -lt 128 ]; then \
	  echo "=== make test: host parallel (unit + meta + non-pipecat integration + dom), ARGS=[$(ARGS)] ===" >>$$HOST_LOG; \
	  $(PY) -m pytest tests/suites/unit tests/suites/meta $$NON_PIPECAT_FILES tests/suites/dom -m "$(HOST_PARALLEL_MARKERS)" -n 4 --dist loadfile -p no:cacheprovider --max-worker-restart=1 $(ARGS) >>$$HOST_LOG 2>&1 || rc=$$?; \
	fi; \
	echo "=== container output ==="; cat $$CONTAINER_LOG; \
	echo "=== host output ==="; cat $$HOST_LOG; \
	rm -f $$CONTAINER_LOG $$HOST_LOG; \
	if [ $$rt_rc -ge 128 ]; then rc=$$rt_rc; fi; \
	if [ $$rc -ge 128 ]; then \
	  echo "=== make test: host half took signal $$rc, container=$$container ==="; \
	  exit $$rc; \
	elif { [ "$$rc" -ne 0 ] && [ "$$rc" -ne 98 ]; } || { [ "$$rt_rc" -ne 0 ] && [ "$$rt_rc" -ne 98 ]; }; then host=FAIL; failed=1; \
	elif [ "$$rc" -eq 98 ] || [ "$$rt_rc" -eq 98 ]; then host=VOID; voided=1; fi; \
	echo "=== make test: container=$$container host=$$host ==="; \
	if [ $$failed -ne 0 ]; then exit 1; elif [ $$voided -ne 0 ]; then exit 98; fi

.PHONY: test-unit unit
test-unit: ## Just the unit suite
	$(RUN) python -m pytest -m unit $(ARGS)

unit: test-unit

.PHONY: test-meta meta
test-meta: ## Repository and test-tooling checks
	$(RUN) python -m pytest -m meta $(ARGS)

meta: test-meta

.PHONY: test-integration integration
test-integration: ## Just the integration suite
	$(RUN) python -m pytest -m "integration and not stt_parity" $(ARGS)

.PHONY: test-stt-parity
test-stt-parity: ## Streaming STT against real Whisper: accuracy bar, latency, trims (run under the exclusive lock)
	$(PY) -m pytest tests/suites/integration/test_speech_read_while_spoken_matches_the_whole_turn.py -m stt_parity $(ARGS)

integration: test-integration

# A unit lane that happens to need a real DOM, not a browser journey — so it
# runs inside `make test` rather than behind an opt-in like e2e. Chromium only;
# `test-e2e` is what pulls the full browser set.
.PHONY: test-dom dom
test-dom: ## Just the DOM lane (one client module per blank page), on the host
# Path-scoped on purpose -- see the note on `test`. The bare marker VOIDs here.
	@$(PY) tests/scripts/launch_context.py
	$(PY) -m pytest tests/suites/dom -m "$(REALTIME_AUDIO_MARKERS)" -p no:cacheprovider $(ARGS)
	$(PY) -m pytest tests/suites/dom -m "dom and not ac1_native_campaign and not realtime_audio and not real_device" -n 4 --dist loadfile -p no:cacheprovider --max-worker-restart=1 $(ARGS)

dom: test-dom

# Nodes whose stimulus only a real device produces (a page the OS really freezes). Collected
# here so `verify_lanes` counts them; no server lane runs them.
.PHONY: test-real-device
test-real-device: ## DOM nodes that need a real device; run on one, not on this host
	$(PY) -m pytest tests/suites/dom -m "dom and real_device" -p no:cacheprovider $(ARGS)

# The current-Chrome lane: the same tests on the Chrome for Testing build pinned
# in tests/chrome-for-testing.json. A missing or different build stops the run.
.PHONY: chrome-for-testing test-dom-current-chrome e2e-current-chrome
chrome-for-testing: ## Install the pinned Chrome for Testing build
	$(PY) tests/scripts/install_chrome_for_testing.py

test-dom-current-chrome: ## The DOM lane on the pinned current Chrome
	@$(PY) tests/scripts/launch_context.py
	THERAPY_BROWSER=current-chrome $(PY) -m pytest tests/suites/dom -m "$(REALTIME_AUDIO_MARKERS)" -p no:cacheprovider $(ARGS)
	THERAPY_BROWSER=current-chrome $(PY) -m pytest tests/suites/dom -m "dom and not ac1_native_campaign and not realtime_audio and not real_device" -n 4 --dist loadfile -p no:cacheprovider --max-worker-restart=1 $(ARGS)

e2e-current-chrome: ## Targeted e2e on the pinned current Chrome: make e2e-current-chrome ARGS="<path> ..."
	@$(PY) tests/scripts/launch_context.py
	THERAPY_BROWSER=current-chrome $(PY) tests/scripts/run_e2e_shards.py --pytest -m e2e $(ARGS)

.PHONY: ac1-native-campaign
ac1-native-campaign: ## Repeat the native sender-overlap arm (N=120 by default)
	$(PY) tests/scripts/run_ac1_native_campaign.py --runs $(N)

# Both halves of `make test` are PATH-scoped, not marker-scoped, which means a new
# Browser runs on the host; server runs in the container. Both halves must be
# up: `make up` first. In-container renderer instability makes this split
# necessary.
.PHONY: test-e2e e2e
test-e2e: ## ALL browser e2e (auto-installs browsers if missing)
	@$(PY) tests/scripts/launch_context.py
	$(UVRUN) playwright install chromium firefox >/dev/null # WebKit is not in this lane.

ifeq ($(strip $(ARGS)),)
	$(PY) tests/scripts/run_e2e_shards.py
else
	$(PY) tests/scripts/run_e2e_shards.py --pytest -m e2e $(ARGS)
endif

e2e: test-e2e

# ---- Voice E2E: push tiers --------------------------------------------------
# T1 runs in the container (real Chrome, real FCM). T2 needs the Android SDK and
# adb, which the runtime image deliberately lacks — it runs on the host, same
# rationale as `typecheck-host`. Emulator green != Samsung Doze green.

.PHONY: e2e-t1
e2e-t1: ## T1: real Chrome push lane (host browser, container server)
	$(UVRUN) playwright install chrome >/dev/null
	$(PY) tests/scripts/run_e2e_shards.py --pytest -m "e2e and t1" $(ARGS)

.PHONY: t2-bootstrap
t2-bootstrap: ## Install/ensure every host dep the Android T2 lane needs (brew openjdk@21, android-commandlinetools cask, sdkmanager packages, AVD), then boot it
	bash tests/scripts/ensure_android_env.sh
	bash tests/scripts/e2e_emulator_up.sh

.PHONY: emu-up
emu-up: ## Boot the AVD + adb reverse tunnels (host) — self-provisions via ensure_android_env.sh
	bash tests/scripts/e2e_emulator_up.sh

.PHONY: emu-down
emu-down: ## Kill the emulator
	adb emu kill || true

.PHONY: ollama-capped
ollama-capped: ## Build the CPU-capped local LLM (set THERAPY_LLM_MODEL=therapy-smollm3-capped)
	ollama create therapy-smollm3-capped -f deploy/ollama/Modelfile.local-capped

.PHONY: e2e-t2
e2e-t2: emu-up ## T2: Android emulator push lane (host venv); tears the emulator down even on kill
	bash tests/scripts/run_t2_with_teardown.sh $(ARGS)

# The one-sided TURN topology lane. It stands up its own non-product Compose
# project (`therapy-turn-path`) with two isolated bridge networks, so it must NOT
# run inside the product container -- it needs a Docker daemon, not a seat in one.
# `addopts` filters `-m "not topology"`, so nothing collects it by accident: asking
# for it by marker is the only way in. See tests/suites/topology/README.md.
.PHONY: test-topology topology
# Marker-scoped to the roles the HOST can run. `topology_app` drives the shipped app
# through the `pwa` profile's browser container and is selected there instead
# (tests/suites/topology/compose.yaml). Deselecting a lane's out-of-scope role is honest;
# collecting it here and skipping it reports work this target never had a topology for.
test-topology: ## Topology: one-sided TURN path, isolated networks (host, own compose project)
	$(PY) -m pytest tests/suites/topology/ -m "topology and not topology_app" $(ARGS)

topology: test-topology

# Collection only -- executes nothing, so it is safe while a gate is in flight. Records what
# each lane CONTAINS, which is the check that would have caught the dom lane rotting for a week.
.PHONY: verify-lanes
verify-lanes: ## Collect every lane, record counts, diff against the last run
	$(PY) tests/scripts/verify_lanes.py $(ARGS)

.PHONY: test-smoke
test-smoke: ## Browser-free capture, backup, password, PIN, route and client contracts
	$(PY) -m pytest -q -p no:cacheprovider -p tests.utils.smoke_plugin \
		tests/suites/dom/test_capture_native_source_marker.py::test_native_marker_graph \
		tests/suites/dom/test_capture_native_source_marker.py::test_native_cutoff_smoke \
		tests/suites/dom/test_a_held_turn_before_the_mic_is_ready_is_not_lost.py::test_cold_worklet_clock_sampling \
		tests/suites/unit/test_capture_navigation_anchor.py::test_native_reader_copy_to_anchor_matches_only_read_source \
		tests/suites/dom/test_capture_clock_checkpoint_refresh.py::test_clock_proof_refreshes_unsafe_first_checkpoint_and_guards_edges \
		tests/suites/unit/test_ordered_dispatch_http.py::test_ordered_dispatch_preserves_capture_mode_on_voice_upload \
		tests/suites/unit/test_capture_smart_turn_endpoint.py::test_smart_turn_fallback_smoke \
		tests/suites/unit/test_reverify_b_carriers.py::test_field_ac10_probe_matches_capture_v62_lifecycle_listener \
		tests/suites/unit/test_backup_reader.py::test_reader_export_preserves_every_source_byte_and_job \
		tests/suites/unit/test_password_policy.py \
		tests/suites/unit/test_account_unlock.py::test_the_right_pin_unlocks_and_marks_the_unlock_time \
		tests/suites/integration/test_route_policy.py::test_manifest_matches_every_fastapi_operation \
		tests/suites/integration/test_static.py::test_every_locale_defines_every_string \
		tests/suites/meta/test_llm_defaults.py::test_ollama_install_instructions_match_the_default \
		tests/suites/meta/test_client_failure_registry.py

.PHONY: test-voice-regressions
test-voice-regressions: ## Check microphone startup, recovery and full-server replies in Chromium
	$(PY) -m pytest -n 0 -q @tests/voice-regressions.txt $(ARGS)

ifneq ($(wildcard src/therapy_care),)
CARE_VOICE_TESTS := \
	tests/care/reload/test_care_graceful_reload.py::test_routing_table_uses_exact_sid_cookie_owner_default_and_body_session_keys \
	tests/care/reload/test_care_graceful_reload.py::test_h11_ingress_keepalive_cutover_peer_header_and_ws_splice
endif

.PHONY: test-voice-parity
test-voice-parity: ## Mandatory production-parity voice ingress, admission-ordering and transport gate
	PYTEST_ADDOPTS= $(PY) -m pytest -q -p no:cacheprovider -p tests.utils.voice_parity_plugin -m "$(if $(CARE_VOICE_TESTS),,integration or e2e)" \
		tests/suites/integration/test_voice_production_parity.py \
		tests/suites/integration/test_accounts_voice_channel_lock.py \
		tests/suites/integration/test_voice_turn_pipeline.py::test_a_suspended_turn_end_cannot_consume_the_next_turn \
		tests/suites/e2e/test_voice_production_parity_e2e.py $(CARE_VOICE_TESTS) $(ARGS)

.PHONY: test-menu-regressions
test-menu-regressions: ## Check notification routing and keyboard-only device unlock through the More menu
	$(PY) -m pytest -n 0 -q @tests/menu-regressions.txt $(ARGS)

.PHONY: test-device-unlock
test-device-unlock: ## Check PINs and passkeys without a reader in Firefox and WebKit
	$(PY) -m pytest -n 0 -q tests/suites/dom/test_device_unlock_without_a_reader.py $(ARGS)

# Path-scoped, not marker-scoped, and deliberately not the whole default selection:
# unscoped this collected 1661 -- the entire unit+integration+dom suite serially, with
# the pipecat integration answering against the host's older pins. A green run of the
# wrong thing under a target called `test-fast`.
.PHONY: test-fast
test-fast: ## Quick unit-only run on the host venv, no container (see `test-unit` for the container)
	$(PY) -m pytest tests/suites/unit $(ARGS)

.PHONY: lint
lint: ## Ruff lint (host)
	$(UVRUN) ruff check .

.PHONY: typecheck
typecheck: ## Pyright in the Linux container (the supported runtime)
	$(RUN) pyright --warnings

# Host Pyright covers every file using platform-specific dependency pins; the
# container run remains authoritative because it matches the supported runtime.
.PHONY: typecheck-host
typecheck-host: ## Pyright on the host, over every file the container run covers
	$(UVRUN) pyright --warnings

.PHONY: verify-longitudinal-loop
verify-longitudinal-loop: ## Verify longitudinal self-knowledge loop (host, isolated data)
	$(PY) tests/scripts/verify_longitudinal_loop.py

.PHONY: coverage
coverage: ## Full in-container suite + coverage report + COV_MIN fail-under gate
	$(RUN) python -m pytest --cov=therapy --cov-report=term-missing \
		--cov-report=xml --cov-fail-under=$(COV_MIN) -p no:cacheprovider $(ARGS)

.PHONY: gates
gates: ## Redesign definition-of-done + security baseline
	$(PY) tests/scripts/check_gates.py

.PHONY: check
check: lint typecheck gates coverage ## Pre-push gate: lint + types + gates + suite w/ coverage floor

# Quiet-host pre-flight + canonical 3x gate, extracted from scratch shell
# scripts into versioned importable modules under tests/scripts/. The preflight
# BLOCKS (exit 2) if the host is too loaded to run a reliable gate — competing
# GUI browsers only; Ollama is required machinery and must never be killed.
# The canonical gate is one attempt, no retry-until-green: a red is evidence.
# The runner supports direct execution from the repository root.
.PHONY: preflight
preflight: ## Quiet-host pre-flight check only (Ollama up, no competing GUI, no stray gate)
	$(PY) tests/scripts/preflight_quiet_host.py

.PHONY: gate
gate: ## Canonical 3x gate: quiet-host preflight + 3x test + 3x e2e (GATE_ARGS=... for extra flags)
	$(PY) tests/scripts/run_canonical_gate.py $(GATE_ARGS)

.PHONY: gate-flake
gate-flake: ## Canonical gate in flake-measurement mode: per-run pass rates instead of first-failure exit
	$(MAKE) gate GATE_ARGS="--measure-flake $(GATE_ARGS)"

.PHONY: hooks
hooks: ## Install the repo git hooks (.githooks) into this clone
	git config core.hooksPath .githooks
	chmod +x .githooks/*
	@echo "Installed: core.hooksPath=.githooks (bypass any hook with --no-verify)."

# --- observability gate tooling -------------------------------

.PHONY: obs-canary-scan
obs-canary-scan: ## Routing/secret canary gate over the fixture corpus
	$(PY) scripts/observability/canary_scan.py fixtures

.PHONY: obs-fixture-hash
obs-fixture-hash: ## Reproducible identity of the observability fixture corpus
	$(PY) scripts/observability/fixture_hash.py

.PHONY: obs-baseline
obs-baseline: ## Telemetry-off/on workload baseline against a running instance
	$(PY) scripts/observability/baseline.py --label off

.PHONY: obs-dashboards
obs-dashboards: ## Regenerate the six Grafana dashboards deterministically
	$(PY) scripts/observability/gen_dashboards.py

.PHONY: obs-fixtures
obs-fixtures: ## Regenerate golden interaction fixtures + canaries
	$(PY) scripts/observability/gen_interaction_fixtures.py
