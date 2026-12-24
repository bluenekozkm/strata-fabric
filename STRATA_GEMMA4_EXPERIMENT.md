# Gemma4-26B-A4B Stabilization Work

This branch contains experimental work on stabilizing decode performance for the Gemma4-26B-A4B MoE model.

## Status: Abandoned (Not Feasible)

The optimization work has been discontinued because:
- Long-context performance (16K→150K tokens) shows unavoidable degradation (2000→445 tok/s)
- This appears to be an architectural limitation of Gemma4, not an implementation issue
- Both Strata (HIP backend) and llama.cpp show similar degradation patterns
- The attention mechanism's O(n²) complexity is the bottleneck

## What Was Accomplished

- Identified and fixed sync detection stalls (cudaStreamSynchronize fix)
- Stabilized production mode: 36-41 tok/s (was 27-37 with variance)
- Added diagnostic events for phase timing analysis
- Validated with 1544 serve tests + 10/10 gemma4 tests

## Why It's Kept

This branch serves as a reference for:
- The diagnostic methodology used
- The sync detection fix that worked
- Benchmark results comparing Gemma4 vs Qwen4 architectures

**Do not merge this branch into main.**
