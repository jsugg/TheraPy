#!/usr/bin/env bash
# Run one e2e node N times, keeping each run's stdout and its server log.
#
# Flake and budget work both need the same thing: N independent runs whose
# artifacts stay separable afterwards. Each server fixture writes to a fresh
# `.e2e-tmp/<kind>-*` and says so when it is torn down (`E2E artifacts:`); the
# directories a run names are symlinked into that run's slot.
#
# Every run's evidence stays on the host, so the loop refuses to start, and
# stops before the next run, below the disk floor (`e2e_disk_guard.py`). The same
# goes for host and container clocks too far apart for a timing assert to mean
# anything (`run_e2e_shards.py --check-clock`).
#
# Usage: tests/scripts/repeat_e2e.sh <label> <count> <pytest-node-id> [extra args]
set -uo pipefail

label=${1:?label}
count=${2:?count}
node=${3:?pytest node id}
shift 3

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"
disk_ok() { uv run --locked python tests/scripts/e2e_disk_guard.py; }
clock_ok() { uv run --locked python tests/scripts/run_e2e_shards.py --check-clock; }
# PASS, VOID or RED for the run whose output starts at byte $2 of the log. `make`
# exits 2 for any failed recipe, so pytest's own status is read from make's
# `Error N` line: 98 is a run whose only failures were certified voids (spec
# ruling 2026-11-08 (3)). The runs are `-s`, so the worker left N4 to this
# reader: a binding GATE_ASSERTION that failed in the run makes it RED.
run_verdict() {
  local code=$1 start=$2 output recipe non_launch
  if [ "$code" -eq 0 ]; then echo PASS; return; fi
  output=$(tail -c +"$((start + 1))" "$log")
  # Only a refusal before pytest began certifies that nothing was measured.
  # Require the anchored guard and its recipe status; quoted test output cannot
  # turn an already-started run into a launch VOID.
  non_launch=$(printf '%s\n' "$output" | sed -E \
    '/^=== LAUNCH CONTEXT: BLOCK .* ===$/d; /^g?make(\[[0-9]+\])?: \*\*\* \[test-e2e\] Error 2$/d; /^[[:space:]]*$/d')
  if [ -z "$non_launch" ] &&
     printf '%s\n' "$output" | grep -q '^=== LAUNCH CONTEXT: BLOCK ' &&
     printf '%s\n' "$output" | grep -qE '^g?make(\[[0-9]+\])?: \*\*\* \[test-e2e\] Error 2$'; then
    echo VOID_LAUNCH
    return
  fi
  recipe=$(printf '%s\n' "$output" \
    | sed -nE 's/^g?make(\[[0-9]+\])?: \*\*\* \[.*\] Error ([0-9]+)$/\2/p' | tail -n 1)
  if [ "$recipe" = 98 ] && ! printf '%s\n' "$output" \
    | grep -E 'GATE_ASSERTION .*"evaluated": ?true' | grep -qE '"passed": ?false'; then
    echo VOID
  else
    echo RED
  fi
}
# The data dir of each server the run whose output starts at byte $1 tore down:
# its `E2E artifacts:` lines (`tests/utils/isolated_server.py`), one per server.
run_servers() {
  tail -c +"$(($1 + 1))" "$log" \
    | sed -nE 's/^E2E artifacts: [a-z]+ (.*) freed=.*$/\1/p' | awk '!seen[$0]++'
}
disk_ok || { status=$?; echo "VOID_SETUP: $label not started" >&2; exit "$status"; }
clock_ok || { status=$?; echo "VOID_SETUP: $label not started" >&2; exit "$status"; }
out=".e2e-tmp/${label}-$(date -u +%Y%m%d-%H%M%S)"
mkdir -p "$out"
echo "$out" > .e2e-tmp/${label}-latest

log="$out/run.log"
{
  echo "=== $label ${count}x @ $(date -u +%FT%TZ) HEAD $(git rev-parse --short HEAD) node=$node ==="
} | tee "$log"

for i in $(seq 1 "$count"); do
  if [ "$i" -gt 1 ]; then
    disk_ok
    status=$?
    if [ "$status" -ne 0 ]; then
      echo "--- STOP before RUN $i: VOID, host disk below its floor $(date -u +%FT%TZ) ---" | tee -a "$log"
      exit "$status"
    fi
    clock_ok
    status=$?
    if [ "$status" -ne 0 ]; then
      echo "--- STOP before RUN $i: VOID, clocks too far apart $(date -u +%FT%TZ) ---" | tee -a "$log"
      exit "$status"
    fi
  fi
  echo -e "\n========== RUN $i / $count — $(date -u +%FT%TZ) ==========" | tee -a "$log"
  start=$(wc -c <"$log")
  make e2e ARGS="$node -p no:randomly -s -v $*" >>"$log" 2>&1
  code=$?
  verdict=$(run_verdict "$code" "$start")
  if [ "$verdict" = VOID_LAUNCH ]; then
    # A make-up caller counts completed "--- RUN" records. Leave this slot
    # uncounted, and never link the preceding run's server to a refused launch.
    echo "--- STOP before RUN $i: VOID, launch context refused $(date -u +%FT%TZ) ---" | tee -a "$log"
    exit "$code"
  fi
  # This run's servers are the ones it says it tore down, whatever fixture made
  # them (`real-voice-*`, `supervised-fault-*`, `lifecycle-fault-*`, ...): never
  # the newest directory of one kind, which is another run's for every other kind.
  linked=0
  first=
  while IFS= read -r server; do
    [ -d "$server" ] || continue
    linked=$((linked + 1))
    if [ "$linked" -eq 1 ]; then
      first=${server#"$root"/}
      ln -sfn "$server" "$out/run-$i-server"
    else
      ln -sfn "$server" "$out/run-$i-server-$linked"
    fi
  done < <(run_servers "$start")
  echo "--- RUN $i exit=$code verdict=$verdict server=${first:-none} $(date -u +%FT%TZ) ---" | tee -a "$log"
done
echo "artifacts: $out"
