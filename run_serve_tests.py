#!/usr/bin/env python3
"""run_serve_tests.py - the serve test suite, sharded over worker processes.

`python3 -m unittest discover -s serve -p 'test_*.py'` runs the ~1500 tests in one process, one at a
time; the suite is wait-bound (fake engines sleeping between tokens, HTTP round trips, subprocess
startups), so most of its wall time is idle waiting.  This runner keeps the same command's semantics
- each test module runs exactly once, in full, in its own process - but spreads the modules over
several worker processes so the waits overlap.

    python3 run_serve_tests.py                # min(cpu_count // 2, 6) workers
    python3 run_serve_tests.py --workers 12
    python3 run_serve_tests.py --only test_server test_parallel     # a subset of modules

A worker that exits non-zero or prints a failure has its whole output shown.  Exit code 0 only when
every worker passed.  The single-process command remains the reference; this is the fast lane.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SERVE = ROOT / "serve"


def all_modules() -> list[str]:
    return sorted(p.stem for p in SERVE.glob("test_*.py"))


def shard(modules: list[str], workers: int) -> list[list[str]]:
    """Round-robin, so each worker gets a spread of sizes.  The heaviest modules go first: their cost
    decides the wall time, and they must not land on the same worker."""
    heavy = {"test_server", "test_parallel", "test_stream_ownership", "test_images", "test_mcp",
             "test_quiet_cancel", "test_thinking_hold", "test_parallel_yield"}
    heavy_first = [m for m in modules if m in heavy] + [m for m in modules if m not in heavy]
    out: list[list[str]] = [[] for _ in range(workers)]
    for i, m in enumerate(heavy_first):
        out[i % workers].append(m)
    return [s for s in out if s]


def run_worker(mods: list[str]) -> subprocess.Popen:
    cmd = [sys.executable, "-m", "unittest", "-v",
           *[f"serve.{m}" for m in mods]]
    return subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, env={**os.environ, "PYTHONUNBUFFERED": "1"})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=min(os.cpu_count() or 2, 6))
    ap.add_argument("--only", nargs="*", default=None, help="run only these modules (no serve. prefix)")
    args = ap.parse_args()

    modules = args.only or all_modules()
    missing = [m for m in modules if not (SERVE / f"{m}.py").exists()]
    if missing:
        print(f"no such module(s): {', '.join(missing)}", file=sys.stderr)
        return 2
    workers = max(1, min(args.workers, len(modules)))
    shards = shard(modules, workers)
    print(f"{len(modules)} modules over {len(shards)} workers "
          f"({', '.join(str(len(s)) for s in shards)} each)", flush=True)

    t0 = time.monotonic()
    running = [(s, run_worker(s)) for s in shards]
    results: list[tuple[list[str], int, str, float]] = []
    for mods, proc in running:
        out, _ = proc.communicate()
        dt = time.monotonic() - t0
        results.append((mods, proc.returncode, out, dt))
        mark = "ok  " if proc.returncode == 0 else "FAIL"
        ran = re.search(r"Ran (\d+) tests? in ([\d.]+)s", out)
        print(f"[{mark}] {len(mods):3d} mods  rc={proc.returncode}  "
              f"{ran.group(1) if ran else '?'} tests in {ran.group(2) if ran else '?'}s  "
              f"(wall since start {dt:.0f}s): {', '.join(mods[:3])}{'...' if len(mods) > 3 else ''}",
              flush=True)

    bad = [r for r in results if r[1] != 0]
    total = sum(int(m.group(1)) for _, rc, out, _ in results for m in [re.search(r"Ran (\d+) tests?", out)] if m)
    for mods, rc, out, _ in bad:
        print(f"\n===== worker FAILED ({', '.join(mods)}) =====\n{out}", flush=True)
    wall = time.monotonic() - t0
    print(f"\n{total} tests, {len(bad)} failed worker(s), wall {wall:.0f}s "
          f"(serial reference: ~455s)", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
