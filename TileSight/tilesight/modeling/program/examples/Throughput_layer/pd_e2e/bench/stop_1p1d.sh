#!/usr/bin/env bash
# Stops only the processes started by start_1p1d.sh (process groups from the pid files in ./current).
HERE=$(cd "$(dirname "$0")" && pwd)
RUN_DIR=${RUN_DIR:-$HERE/current}
for r in decode prefill proxy; do
  f="$RUN_DIR/$r.pid"; [ -f "$f" ] || continue
  pid=$(cat "$f")
  if kill -0 "$pid" 2>/dev/null; then kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid"; echo "stopped $r ($pid)"; fi
done
sleep 5
for r in decode prefill proxy; do
  f="$RUN_DIR/$r.pid"; [ -f "$f" ] || continue
  pid=$(cat "$f"); kill -0 "$pid" 2>/dev/null && kill -KILL -- "-$pid" 2>/dev/null
  rm -f "$f"
done
true
