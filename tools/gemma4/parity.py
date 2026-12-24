"""tools/gemma4/parity.py - the gemma4 engine family's exit gate vs the llama.cpp reference dumps:
strata-gemma4's greedy run on the same raw token ids, the same GGUF, the same box.

The engine is run separately (strata-gemma4 --model GGUF --tokens IDS --n N --dump-full-logits F
--dump-layers G); this harness compares its dumps with the llama.cpp reference dumps
(<name>.ids/.full/.top2/.layers, written by tools/gemma4/gemma4_llama_dump.cpp).  Raw ids only - no
chat template, no tokenization: the prompt ids come from the reference's <name>.ids.

Per prompt it reports:
  - the greedy tokens that agree (of n) and the first divergence, with both engines' top-1/top-2 ids,
    logits and margins there (a near tie is a margin < 0.05).  INFORMATIONAL: exact token equality with
    the reference is NOT the gate - the reference ran llama.cpp's f16 GELU table + Q8_K activations + f16
    KV, so on identical inputs its hidden states already differ from an exact engine's by ~1e-2 at layer 0
    growing to ~2e-1 by layer 29, and that chain noise can invert an argmax;
  - the per-layer hidden-state relative error ||engine - ref|| / ||ref||, max over positions, plus the
    per-layer ABSOLUTE max/mean per-element diff over the same rows (a deep-layer rel spike may be a
    small-norm reference row inflating the denominator, not a large absolute divergence).  The
    reference zero-fills the rows its chunked prefill did not keep (everything before the LAST prefill
    ubatch chunk, all layers); those all-zero rows are excluded from the error stats and counted;
  - the full-logit statistics over the steps where the two engines still share a context (the steps up
    to and including the first divergence): max abs diff and mean KL(reference || engine);
  - the error profile split at the sliding-window boundary (--swa-window, default 1024), so an eviction
    bug shows as a jump at that position.

The gate is TOLERANCE: a profile that tracks the f16 envelope above is a PASS.  NaNs/inf, a shape
mismatch, an explosion (>= 10x the envelope) or the layer-0 input-construction signature (>= 0.5) are
structural bugs and FAIL.  A smooth profile over the measured envelope (max per-layer err >= 1.0 without
the signatures above) is a WARN - the f16 chain compounding on a harder prompt - and the orchestrator
adjudicates.  The engine must not be edited to match the reference's tokens: importing the reference's
f16 precision is a regression.

    python3 tools/gemma4/parity.py --dumps DIR --engine-full 'OUT/parity_{name}.full' \
        --engine-layers 'OUT/parity_{name}.layers' --out FILE [--n N] [--only a,b,c] [--swa-window 1024]

Paths may contain {name}, substituted per prompt; without {name} the same file serves every selected
prompt (single-prompt runs).  All reads are memmap + chunked - the dumps are hundreds of MB, nothing is
slurped.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

N_LAYER, N_EMBD = 30, 2816   # the reference dumps' geometry: [pos][30][2816] f32
ROW_CHUNK = 16               # positions per comparison chunk: 16 * 30 * 2816 * 4 B ~ 5 MB per side
NEAR_TIE = 0.05              # a top1-top2 margin below this is a near tie (the parity convention)
MAX_WARN_REL = 1.0           # per-layer max rel err above this: over the measured full-chain envelope
                             # (~2e-1 at L29 on short).  Smooth + finite = the f16 chain compounding on a
                             # harder prompt: WARN, the orchestrator adjudicates.  NOT a structural fail.
EXPLODE_REL = 10.0           # orders of magnitude above the envelope = a structural explosion: FAIL
L0_STRUCTURAL = 0.5          # layer 0 at/above this = the input-construction bug signature (measured:
                             # 1.4 for a wrong-embedding-row bug; the envelope at L0 is ~2e-2): FAIL


def die(msg: str) -> None:
    raise SystemExit(msg)


def read_prompt_ids(path: Path) -> list[int]:
    """<name>.ids: the dumper's stdout line 1 - 'prompt: id id ...'; strip the prefix, keep the ids."""
    line = path.read_text(encoding="utf-8").splitlines()[0]
    if line.startswith("prompt:"):
        line = line[len("prompt:"):]
    try:
        ids = [int(x) for x in line.split()]
    except ValueError:
        die(f"{path}: cannot parse ids out of {line[:60]!r}")
    if not ids:
        die(f"{path}: no ids")
    return ids


def row_count(path: Path, row_floats: int, what: str) -> int:
    size = path.stat().st_size
    per = row_floats * 4
    if size % per:
        die(f"{path}: {what} size {size} is not a multiple of the row size {per}")
    return size // per


def top2_of(row: np.ndarray) -> tuple[int, float, int, float]:
    """(id1, logit1, id2, logit2) of one logits row, in descending logit order."""
    idx = np.argpartition(row, -2)[-2:]
    idx = idx[np.argsort(row[idx], kind="stable")]
    return int(idx[1]), float(row[idx[1]]), int(idx[0]), float(row[idx[0]])


def log_softmax_row(x: np.ndarray) -> np.ndarray:
    m = x.max()
    x = x - m
    return x - np.log(np.exp(x).sum())


def compare(name: str, dumps: Path, full_pat: str, layers_pat: str, n_override: int, swa: int) -> dict:
    ref_ids = dumps / f"{name}.ids"
    ref_full = dumps / f"{name}.full"
    ref_top2 = dumps / f"{name}.top2"
    ref_layers = dumps / f"{name}.layers"
    for p in (ref_ids, ref_full, ref_top2, ref_layers):
        if not p.exists():
            die(f"{name}: missing reference dump {p}")
    eng_full = Path(full_pat.replace("{name}", name)) if "{name}" in full_pat else Path(full_pat)
    eng_layers = Path(layers_pat.replace("{name}", name)) if "{name}" in layers_pat else Path(layers_pat)
    for p in (eng_full, eng_layers):
        if not p.exists():
            die(f"{name}: missing engine dump {p}")

    ids = read_prompt_ids(ref_ids)
    P = len(ids)
    # n and the vocab size come from the reference dumps' own sizes: top2 is [step][4] f32, full [step][V] f32
    n_ref = row_count(ref_top2, 4, "top2")
    if n_ref == 0:
        die(f"{name}: {ref_top2} has no steps")
    V = row_count(ref_full, n_ref, "full")
    if V == 0:
        die(f"{name}: {ref_full} has no logits")
    n = n_override if n_override > 0 else n_ref
    if n > n_ref:
        die(f"{name}: --n {n} > the reference's {n_ref} steps")

    exp_rows = P + n - 1
    ref_rows = row_count(ref_layers, N_LAYER * N_EMBD, "layers")
    eng_rows = row_count(eng_layers, N_LAYER * N_EMBD, "layers")
    eng_steps = row_count(eng_full, V, "full")
    structural = []
    if ref_rows != exp_rows:
        structural.append(f"reference layers rows {ref_rows} != prompt {P} + n {n} - 1 = {exp_rows}")
    if eng_rows != exp_rows:
        structural.append(f"engine layers rows {eng_rows} != prompt {P} + n {n} - 1 = {exp_rows}")
    if eng_steps < n:
        structural.append(f"engine full logits has {eng_steps} steps < n {n}")
    if structural:
        return {"name": name, "P": P, "n": n, "V": V, "swa": swa, "structural": structural,
                "verdict": "FAIL (structural)"}

    # ---- the greedy tokens: the engine's = the argmax of its dumped (post-softcap) logits - the engine
    # argmaxes the very buffer it dumps; the reference's = its top2 id1 column
    ref_t2 = np.fromfile(ref_top2, dtype=np.float32).reshape(-1, 4)
    ref_gen = ref_t2[:, 0].astype(np.int64)
    ref_mm = np.memmap(ref_full, dtype=np.float32, mode="r").reshape(-1, V)
    eng_mm = np.memmap(eng_full, dtype=np.float32, mode="r").reshape(-1, V)
    eng_gen = np.empty(n, dtype=np.int64)
    for i in range(n):
        eng_gen[i] = np.argmax(np.asarray(eng_mm[i]))
    same = 0
    while same < n and eng_gen[same] == ref_gen[same]:
        same += 1

    # ---- the per-layer hidden-state error over the rows where both engines saw the same history
    # (rows 0..P-1: the prompt; rows P..P+same-1: the agreed generated tokens) and the reference has data
    npos = min(ref_rows, eng_rows, P + same)
    refL = np.memmap(ref_layers, dtype=np.float32, mode="r").reshape(-1, N_LAYER, N_EMBD)
    engL = np.memmap(eng_layers, dtype=np.float32, mode="r").reshape(-1, N_LAYER, N_EMBD)
    layer_max = np.full(N_LAYER, -np.inf)
    abs_max = np.full(N_LAYER, -np.inf)     # max per-element |engine - ref| over the same rows
    abs_sum = np.zeros(N_LAYER)             # sum of the per-row mean |engine - ref| ...
    abs_cnt = np.zeros(N_LAYER, dtype=np.int64)   # ... over the rows that contribute to it
    pre_max = np.full(N_LAYER, -np.inf)     # positions < swa
    post_max = np.full(N_LAYER, -np.inf)    # positions >= swa (the eviction side)
    zeros_per_layer = np.zeros(N_LAYER, dtype=np.int64)
    pre_n = post_n = 0
    finite_errs: list[np.ndarray] = []
    for r0 in range(0, npos, ROW_CHUNK):
        r1 = min(r0 + ROW_CHUNK, npos)
        ref = np.asarray(refL[r0:r1])
        eng = np.asarray(engL[r0:r1])
        if not (np.isfinite(ref).all() and np.isfinite(eng).all()):
            structural.append(f"non-finite values in the layer dumps at rows {r0}..{r1 - 1}")
            break
        dif = eng - ref
        rn = np.linalg.norm(ref, axis=2)                     # [c, 30]: the reference's own row norms
        dn = np.linalg.norm(dif, axis=2)
        has = rn > 0                                         # the reference zero-filled these rows: excluded
        zeros_per_layer += np.sum(~has, axis=0)
        rel = np.where(has, dn / np.maximum(rn, 1e-30), np.nan)
        relm = np.where(np.isnan(rel), -np.inf, rel)
        layer_max = np.maximum(layer_max, relm.max(axis=0))
        # the absolute stats answer what the relative ones can't: a deep-layer rel spike may be a
        # small-norm reference row inflating the denominator, not a large absolute divergence
        ad = np.abs(dif)
        abs_max = np.maximum(abs_max, np.where(has, ad.max(axis=2), -np.inf).max(axis=0))
        abs_sum += (ad.mean(axis=2) * has).sum(axis=0)
        abs_cnt += has.sum(axis=0)
        pos = np.arange(r0, r1)[:, None]
        pre = has & (pos < swa)
        post = has & (pos >= swa)
        pre_max = np.maximum(pre_max, np.where(pre, relm, -np.inf).max(axis=0))
        post_max = np.maximum(post_max, np.where(post, relm, -np.inf).max(axis=0))
        pre_n += int(pre.sum())
        post_n += int(post.sum())
        finite_errs.append(rel[has])

    # ---- the logits: over the steps that still share a context (0..same; at step same+1 the engines fed
    # different tokens, so the contexts differ), max abs diff + mean KL(reference || engine), both sides
    # post-softcap
    nsteps = min(n, same + 1)
    max_abs = 0.0
    kl_sum = 0.0
    for i in range(nsteps):
        r = np.asarray(ref_mm[i], dtype=np.float64)
        e = np.asarray(eng_mm[i], dtype=np.float64)
        max_abs = max(max_abs, float(np.abs(r - e).max()))
        lr = log_softmax_row(r)
        le = log_softmax_row(e)
        kl_sum += float(np.exp(lr) @ (lr - le))
    mean_kl = kl_sum / nsteps if nsteps else 0.0

    # ---- the divergence margins (informational): both engines' top-2 at the first divergent step
    div = None
    if same < n:
        e1, el1, e2, el2 = top2_of(np.asarray(eng_mm[same], dtype=np.float64))
        r1i, rl1, r2i, rl2 = int(ref_t2[same, 0]), float(ref_t2[same, 1]), int(ref_t2[same, 2]), float(ref_t2[same, 3])
        # the reference top2's id1 must be its own argmax (a corrupt-dump guard)
        if r1i != int(np.argmax(np.asarray(ref_mm[same]))):
            structural.append(f"{ref_top2}: step {same} id1 {r1i} != argmax of {ref_full}")
        div = {"step": same, "engine": (e1, el1, e2, el2), "ref": (r1i, rl1, r2i, rl2),
               "near_tie": (el1 - el2) < NEAR_TIE or (rl1 - rl2) < NEAR_TIE}

    finite_lm = layer_max[np.isfinite(layer_max)]
    worst_val = float(finite_lm.max()) if finite_lm.size else float("inf")
    if not structural and worst_val >= EXPLODE_REL:
        structural.append(f"per-layer max rel err {worst_val:.4f} >= {EXPLODE_REL} (orders of magnitude "
                          f"above the f16 envelope = a structural explosion)")
    if not structural and np.isfinite(layer_max[0]) and layer_max[0] >= L0_STRUCTURAL:
        structural.append(f"layer 0 rel err {layer_max[0]:.4f} >= {L0_STRUCTURAL} (the input-construction "
                          f"bug signature; the envelope at L0 is ~2e-2)")
    if structural:
        verdict = "FAIL (structural)"
    elif worst_val >= MAX_WARN_REL:
        verdict = "WARN (over envelope, smooth)"
    else:
        verdict = "PASS (tolerance)"
    return {"name": name, "P": P, "n": n, "V": V, "swa": swa, "same": same, "npos": npos, "nsteps": nsteps,
            "div": div, "layer_max": layer_max, "abs_max": abs_max,
            "abs_mean": np.where(abs_cnt > 0, abs_sum / np.maximum(abs_cnt, 1), np.nan),
            "pre_max": pre_max, "post_max": post_max,
            "zeros_per_layer": zeros_per_layer, "pre_n": pre_n, "post_n": post_n,
            "median": float(np.median(np.concatenate(finite_errs))) if finite_errs else float("nan"),
            "max_abs": max_abs, "mean_kl": mean_kl, "structural": structural, "verdict": verdict}


def fmt_grid(vals: list[str]) -> str:
    return "\n".join("       " + "  ".join(vals[i:i + 6]) for i in range(0, N_LAYER, 6))


def fmt_layer_max(layer_max: np.ndarray) -> str:
    toks = [f"L{i:02d} {v:.4f}" if np.isfinite(v) else f"L{i:02d} n/a" for i, v in enumerate(layer_max)]
    return fmt_grid(toks)


def fmt_layer_abs(abs_max: np.ndarray, abs_mean: np.ndarray) -> str:
    toks = []
    for i in range(N_LAYER):
        if np.isfinite(abs_max[i]):
            toks.append(f"L{i:02d} {abs_max[i]:.4g}/{abs_mean[i]:.4g}")
        else:
            toks.append(f"L{i:02d} n/a")
    return fmt_grid(toks)


def render(r: dict) -> str:
    if "same" not in r:                       # the shapes did not line up: nothing to compare
        out = [f"== {r['name']}: prompt {r['P']} ids, n = {r['n']} steps"]
        for s in r["structural"]:
            out.append(f"   STRUCTURAL: {s}")
        return "\n".join(out)
    same, n = r["same"], r["n"]
    out = [f"== {r['name']}: prompt {r['P']} ids, n = {r['n']} steps, vocab {r['V']}",
           f"   greedy agreement (informational): {same}/{n} tokens equal"]
    if r["div"] is not None:
        d = r["div"]
        e1, el1, e2, el2 = d["engine"]
        r1i, rl1, r2i, rl2 = d["ref"]
        tie = " NEAR TIE" if d["near_tie"] else " no near tie (both margins >= 0.05)"
        out.append(f"   first divergence: step {d['step']} - engine top1 {e1} (logit {el1:.4f}, margin "
                   f"{el1 - el2:.4f}) vs ref top1 {r1i} (logit {rl1:.4f}, margin {rl1 - rl2:.4f}) -"
                   f" engine top2 {e2} ({el2:.4f}), ref top2 {r2i} ({rl2:.4f});{tie}")
    else:
        out.append("   no divergence within n steps")
    out.append(f"   layers: comparable rows {r['npos']} (prompt {r['P']} + agreed tokens {same}; up to the "
               f"divergence), zero reference rows excluded: {int(r['zeros_per_layer'].sum())} "
               f"(pos, layer) entries")
    nz = np.nonzero(r["zeros_per_layer"])[0]
    if nz.size:
        out.append("       zero rows per layer: " + ", ".join(f"L{l} x{int(r['zeros_per_layer'][l])}" for l in nz))
    out.append(f"   per-layer max rel err (max over positions): worst L{int(np.argmax(r['layer_max']))} "
               f"{r['layer_max'].max():.4f}, median {r['median']:.5f}")
    out.append(fmt_layer_max(r["layer_max"]))
    out.append("   per-layer abs diff (max/mean per element over the same rows):")
    out.append(fmt_layer_abs(r["abs_max"], r["abs_mean"]))
    pre, post = r["pre_max"].max(), r["post_max"].max()
    pre_s = f"{pre:.4f} ({r['pre_n']} entries)" if r["pre_n"] else "no comparable positions"
    post_s = f"{post:.4f} ({r['post_n']} entries)" if r["post_n"] else "no comparable positions"
    out.append(f"   swa boundary split: positions <{r['swa']} max {pre_s}; positions >={r['swa']} max {post_s}")
    out.append(f"   logits over {r['nsteps']} comparable steps: max abs diff {r['max_abs']:.4f}, "
               f"mean KL(ref||engine) {r['mean_kl']:.5f}")
    out.append(f"   verdict: {r['verdict']}")
    for s in r["structural"]:
        out.append(f"   STRUCTURAL: {s}")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dumps", required=True, help="the reference dump dir: <name>.ids/.full/.top2/.layers")
    ap.add_argument("--engine-full", required=True,
                    help="the engine's --dump-full-logits file(s); {name} is substituted per prompt")
    ap.add_argument("--engine-layers", required=True,
                    help="the engine's --dump-layers file(s); {name} is substituted per prompt")
    ap.add_argument("--out", required=True, help="the report file (the same text goes to stdout)")
    ap.add_argument("--n", type=int, default=0, help="override the compared generation steps (default: from the dumps)")
    ap.add_argument("--only", default="", help="comma-separated prompt names to compare (default: every <name>.ids)")
    ap.add_argument("--swa-window", type=int, default=1024, help="the sliding-window size, for the boundary split")
    a = ap.parse_args()

    dumps = Path(a.dumps)
    names = sorted(p.stem for p in dumps.glob("*.ids"))
    if a.only:
        want = [s.strip() for s in a.only.split(",") if s.strip()]
        missing = [w for w in want if w not in names]
        if missing:
            die(f"--only: no <name>.ids in {dumps} for {missing}")
        names = want
    if not names:
        die(f"no <name>.ids in {dumps}")

    lines = [f"gemma4 parity: {len(names)} prompts, swa window {a.swa_window}",
             f"dumps: {dumps}", f"engine full: {a.engine_full}", f"engine layers: {a.engine_layers}", ""]
    results = []
    for name in names:
        r = compare(name, dumps, a.engine_full, a.engine_layers, a.n, a.swa_window)
        results.append(r)
        block = render(r)
        lines.append(block)
        print(block, flush=True)
        lines.append("")
    passed = sum(1 for r in results if r["verdict"].startswith("PASS"))
    warns = sum(1 for r in results if r["verdict"].startswith("WARN"))
    summary = [f"gate: {passed}/{len(results)} prompts PASS"
               + (f", {warns} WARN (over the measured envelope but smooth - the orchestrator adjudicates)"
                  if warns else "")
               + " (tolerance-based; greedy token agreement is informational - the reference's f16 path "
                 "can invert an argmax)"]
    for r in results:
        if r["structural"]:
            summary.append(f"   {r['name']}: {r['verdict']} - {r['structural'][0]}")
        else:
            summary.append(f"   {r['name']}: {r['verdict']} - greedy {r['same']}/{r['n']}, "
                           f"max layer err {r['layer_max'].max():.4f}, max abs logit diff {r['max_abs']:.4f}, "
                           f"mean KL {r['mean_kl']:.5f}")
    lines.extend(summary)
    text = "\n".join(lines)
    print("\n".join(summary), flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")
    print(f"\nreport written to {out}", flush=True)
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
