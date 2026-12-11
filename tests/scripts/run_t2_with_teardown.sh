#!/usr/bin/env bash
# Run the Android T2 e2e lane and ALWAYS tear the emulator down afterwards —
# even when the harness is killed, hangs, or crashes mid-run.
#
# The emulator is booted (or already up) with `make emu-up` before this runs;
# our job is to guarantee it comes down again. A plain `exec pytest` cannot do
# that: `exec` replaces the shell, so an EXIT/INT/TERM trap installed before it
# would be discarded with the shell it lives in, orphaning the AVD (measured
# 5GB RSS + a CPU core until manually killed). So pytest runs as a child here
# and the trap fires on every exit path the shell can observe — normal finish,
# SIGINT (Ctrl-C), and SIGTERM (a `make`/harness kill that lands on this shell).
#
# Teardown is `adb emu kill` (the AVD's graceful shutdown), not `kill -9` on
# qemu: the emulator gets a chance to finalise its state and release its RAM.
# It is idempotent — `|| true` — and safe to run whether or not an emulator is
# actually up (a `t2-bootstrap` that boots then never runs this is still
# orphan-prone; call `make emu-down` to recover that).
set -euo pipefail

# adb is not on PATH in the Makefile's non-interactive shell; resolve the real
# one so the trap can reach it on teardown.
if command -v adb >/dev/null 2>&1; then
  ADB="${ADB:-$(command -v adb)}"
else
  ADB="${ADB:-/usr/local/share/android-commandlinetools/platform-tools/adb}"
fi

down() {
  $ADB emu kill >/dev/null 2>&1 || true
}
# EXIT catches the normal finish and any `exit`; INT/TERM cover Ctrl-C and a
# harness kill that reaches this shell before the child does.
trap down EXIT INT TERM

. tests/scripts/ensure_android_env.sh

# Run pytest as a CHILD, not `exec`, so the traps above survive the run and the
# emulator is torn down on every exit path. Invoked through uv to match the
# Makefile host lane: the environment is re-checked against uv.lock per run,
# and --locked reports drift instead of silently resyncing mid-lane.
# The EXIT trap tears the emulator down whether pytest passes or fails.
uv run --locked python tests/scripts/run_e2e_shards.py --pytest -m "e2e and t2" "$@"
