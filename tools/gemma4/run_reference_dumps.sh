#!/bin/bash
# tools/gemma4/run_reference_dumps.sh - the gemma4 reference dumps, with the memory guards that the
# 2026-12-22 OOM incident demanded.
#
# The strata engine that serves the agent sessions holds ~17 GB (VRAM + pinned RAM) while it is loaded.
# The dumps run the 16.8 GB model on the CPU and need gigabytes of their own; together they exceed this
# machine's 31 GB, the kernel swaps, and the OOM killer takes the engine (which then cold-restarts for
# minutes - the "lost connection" that is really an OOM).  So:
#
#   1. this script REFUSES to run while any engine instance is loaded (router state must be "idle");
#      wrap it in the sleep-and-run wrapper so the engine sleeps first and wakes on the next request:
#
#        ~/.agents/skills/sleep-and-run/scripts/sleep_and_run.py -- tools/gemma4/run_reference_dumps.sh
#
#   2. each dump runs alone, with a watchdog that kills it if its anonymous memory passes
#      ANON_LIMIT_MB (default 8 GiB) - a fat context or an arena blow-up dies early instead of
#      taking the machine with it;
#
#   3. MALLOC_ARENA_MAX=2 caps the per-thread arenas (six CPU threads x 128 experts otherwise
#      fragment malloc into gigabytes - the same env the router sets for its llama.cpp models).
#
# The dumper sizes its own context to the sequence (prompt + generation + margin, n_ubatch <= 256),
# so a dump never allocates the model's 262144-token KV cache.  Rebuild the dumper before a run if
# its source changed; all four dumps must come from the same binary (chunked prefill moves the last
# bits of the logits).
set -euo pipefail
cd "$(dirname "$0")/../.."

ROUTER=${ROUTER:-http://127.0.0.1:8080}
MODEL=${MODEL:-$HOME/Workspaces/lmstudio-models/HauhauCS/Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-MTP/Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf}
DUMP=build-llama-ref/bin/gemma4_llama_dump
OUT=bench/gemma4/dumps
ANON_LIMIT_MB=${ANON_LIMIT_MB:-8192}

[ -x "$DUMP" ] || { echo "missing $DUMP - build it first (the cpp header has the g++ line)"; exit 1; }
mkdir -p "$OUT"

state=$(curl -s --max-time 5 "$ROUTER/router/status" 2>/dev/null \
        | python3 -c 'import json,sys; print(json.load(sys.stdin)["state"])' 2>/dev/null || echo unknown)
if [ "$state" != "idle" ]; then
    echo "refusing: the router reports state '$state' - a strata engine is loaded or loading."
    echo "sleep it first:  ~/.agents/skills/sleep-and-run/scripts/sleep_and_run.py -- $(realpath "$0")"
    exit 1
fi

export MALLOC_ARENA_MAX=2

run_dump() {
    local name=$1 n=$2
    echo "=== $name start $(date +%T) ==="
    free -h | head -2
    "$DUMP" --model "$MODEL" --ngl 0 \
        --prompt "$(cat bench/gemma4/prompts/$name.txt)" --n "$n" \
        --dump-layers "$OUT/$name.layers" --dump-logits "$OUT/$name.top2" \
        --dump-full-logits "$OUT/$name.full" \
        > "$OUT/$name.stdout" 2> "$OUT/$name.stderr" &
    local pid=$! peak=0 a rc=0
    while kill -0 "$pid" 2>/dev/null; do
        a=$(awk '/^RssAnon/{print $2}' "/proc/$pid/status" 2>/dev/null || echo 0); a=${a:-0}
        [ "$a" -gt "$peak" ] && peak=$a
        if [ $((peak / 1024)) -gt "$ANON_LIMIT_MB" ]; then
            echo "WATCHDOG: $name anonymous memory passed $ANON_LIMIT_MB MiB - killing the dump"
            kill -9 "$pid" 2>/dev/null || true
        fi
        sleep 0.3
    done
    wait "$pid" || rc=$?
    head -1 "$OUT/$name.stdout" > "$OUT/$name.ids" 2>/dev/null || true
    echo "=== $name rc=$rc peak_anon_MB=$((peak / 1024)) end $(date +%T) ==="
    free -h | head -2
    if [ "$rc" -ne 0 ]; then
        echo "FAILED: $name (rc=$rc) - see $OUT/$name.stderr"
        exit "$rc"
    fi
}

# all four, from this one binary: the parity set must be self-consistent
run_dump short 64
run_dump medium 64
run_dump swa_before 64
run_dump swa_cross 96

echo ALL_DONE
echo "next: sanity-check the dumps (task 002), write bench/gemma4/dumps/manifest.txt, then commit the tool."