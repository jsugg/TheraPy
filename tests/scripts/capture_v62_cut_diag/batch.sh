#!/bin/bash
# usage: batch.sh <out_dir> <prefix> <node> <from> <to> [max_failures]
# One shared lock hold; one pytest process and one log per run; memory floor checked before each.
# LOCK is the host's lock command; PY defaults to the checkout's venv.
cd "$(dirname "$0")/../../.."
LOCK=${LOCK:?set LOCK to the host lock command}
PY=${PY:-$PWD/.venv/bin/python}
out=$1; prefix=$2; node=$3; from=$4; to=$5; maxf=${6:-0}
mkdir -p "$out"
$LOCK -s bash -c '
PY=$1; out=$2; prefix=$3; node=$4; from=$5; to=$6; maxf=$7
for i in $(seq $from $to); do
  if [ "$maxf" -gt 0 ]; then
    f=$(grep -l "^FAILED " $out/$prefix-*.log 2>/dev/null | wc -l)
    [ "$f" -ge "$maxf" ] && { echo "STOP failures=$f"; exit 0; }
  fi
  avail=$(awk "/MemAvailable/ {print int(\$2/1024)}" /proc/meminfo)
  if [ "$avail" -lt 1500 ]; then echo "LOWMEM $avail at run $i"; exit 3; fi
  log=$out/$prefix-$i.log
  echo "MEM_AVAILABLE_MB=$avail" > $log
  echo "LOADAVG=$(cut -d" " -f1-3 /proc/loadavg)" >> $log
  echo "HOST_OFFSET_US=$($PY -c "import time;print(time.time_ns()//1000-time.monotonic_ns()//1000)")" >> $log
  $PY -m pytest "$node" -m dom -p no:randomly -p no:cacheprovider -s -v >> $log 2>&1
  echo EXIT=$? >> $log; echo "LOADAVG_END=$(cut -d" " -f1-3 /proc/loadavg)" >> $log
  echo "$i $(grep -oE "[0-9]+ (passed|failed)" $log | tail -1)"
done' _ "$PY" "$out" "$prefix" "$node" "$from" "$to" "$maxf"
