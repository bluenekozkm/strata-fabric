"""tools/mtp_fixture.py - the qwen4exp MTP block (blk.40) as a golden reference, in numpy.

    python3 tools/mtp_fixture.py --gguf <model>-00001-of-00002.gguf [--out golden/] [--seed N]

The block is transcribed from mainline llama.cpp's `graph_mtp` (the qwen4exp MTP graph) and runs the REAL
dequantized weights of the file: per-stream hnorm, the enorm repeated over the streams, the eh_proj fusion,
the two hyper-connection mixers with the FUSED `hc_*_down_inject` (down rows first, then the hc inject rows),
DENSE attention over the draft's own K/V (the MtpDrafter's contract - identical to the model's sparse
selection below the indexer's top-k), IMRoPE (text: t = h = w = pos, NEOX pairs over the first 64 of the
256 head dims), the softmax-top-8 MoE with the renormalised router and the sigmoid-gated shared expert, and
the `nextn.hc_head_*` output mixer.  Two draft steps run from a seeded synthetic hc state; the second reads
the first step's K/V cell, so the cache write/read is pinned too.

WHAT THE GOLDEN IS FOR.  `--out DIR` writes every stage of both steps as raw float64 blobs plus a manifest
of FNV-1a-64 digests (the tests/quant/golden_x86.txt convention), and the two input rows (input_h.f64,
input_tokens.i32) so a C++ test can replay the exact same inputs.  The digests record that the FIXTURE is
deterministic - regenerating must reproduce them; they are not a parity target for the engine's float32
kernels, whose accumulation order differs.  The C++ parity test (src/core/mtp_fixture_parity.cpp) holds its
kernels to the .f64 blobs with per-stage tolerances, the way src/kernels/qsa_parity.cpp holds to its double
reference.

THE READINGS A TRANSCRIPTION GETS WRONG, each checked against a rival that must differ MATERIALLY
(--no-check skips the rivals).  This is qsa_parity.cpp's lesson: a test that only checks the right reading
passes against either of two wrong ones.

  1. the hc gammas reshape [d + n_embd*s] (stream-major flat, what gr.cu's gr_norm_kernel indexes), not
     [d*hc + s];
  2. the gammas are used AS-IS - the converter folds +1 into every *.norm.weight (mainline
     conversion/qwen.py, Qwen3NextModel.modify_tensors inherited by Qwen4ExpTextModel), so the runtime is
     rms(x)*gamma with no +1, matching gr.cu:157 and llama.cpp's build_norm;
  3. eh_proj's input is [enorm(e) ; hnorm(h)] per stream - not the reverse;
  4. down_inject's rows: the first hc_lr rows are `down`, the last hc rows are `inject` - not reversed;
  5. hnorm is PER STREAM (one RMS over each stream's 2048 dims), not one RMS over all 8192 (Flash-Next's
     default before --mtp-hnorm);
  6. the inject rows carry the 1/hc scale before the 2*sigmoid of the combine;
  7. the attention gate is the SECOND half of each head's 512-wide q block;
  8. rope pairs are NEOX (i, i + n_rot/2), not adjacent.

Dependencies: python3 and numpy; the dequantizers come from tools/_paths.gguf_lib (the vendored gguf-py).
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

try:
    from _paths import gguf_lib
    gguf = gguf_lib()
    gguf_dequantize = gguf.quants.dequantize
except ImportError as e:  # a missing dependency must be explicit, not a traceback
    sys.stderr.write(f"mtp_fixture: missing dependency: {e}\n")
    sys.exit(3)

QT = gguf.GGMLQuantizationType

# the geometry, read from the file's metadata by the caller's model; pinned here because the golden's
# shape names encode them (q4_lite: include/strata/core/geometries/q4_lite.hpp)
N_EMBD  = 2048
HC      = 4
HC_LR   = 256
HC_DIM  = HC * N_EMBD          # 8192
N_HEAD  = 16
N_KV    = 2
HEAD_DIM = 256
N_EXPERT = 256
TOP_K    = 8
N_FF     = 512
N_ROT    = 64                  # qwen4exp.rope.dimension_count
FREQ_BASE = 1e7                # qwen4exp.rope.freq_base
EPS      = 1e-6                # qwen4exp.attention.layer_norm_rms_epsilon
KQ_SCALE = 1.0 / np.sqrt(HEAD_DIM)

# block sizes (values, bytes) for the types a token_embd.weight can carry; a row is sliced by whole
# blocks, so N_EMBD must be a multiple of the block's value count (it is: 2048)
ROW_BLOCK = {
    "Q4_0": (32, 18), "Q4_1": (32, 20), "Q5_0": (32, 22), "Q5_1": (32, 24), "Q8_0": (32, 34),
    "IQ4_NL": (32, 18), "IQ4_XS": (256, 136),
    "Q2_K": (256, 84), "Q3_K": (256, 110), "Q4_K": (256, 144), "Q5_K": (256, 176), "Q6_K": (256, 210),
}

# the 30 blk.40 tensors, grouped by what they feed.  The indexer's four are listed for completeness: the
# dense draft attention never reads them (mtp.hpp's contract), and the fixture refuses a file that lacks
# any of the other 26.
MTP_TENSORS = [
    "nextn.eh_proj.weight", "nextn.enorm.weight", "nextn.hnorm.weight",
    "nextn.hc_head_norm.weight", "nextn.hc_head_down.weight", "nextn.hc_head_up.weight",
    "hc_attn_norm.weight", "hc_attn_down_inject.weight", "hc_attn_up.weight",
    "hc_ffn_norm.weight", "hc_ffn_down_inject.weight", "hc_ffn_up.weight",
    "attn_q.weight", "attn_q_norm.weight", "attn_k.weight", "attn_k_norm.weight",
    "attn_v.weight", "attn_output.weight",
    "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight",
    "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
    "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
    "indexer.q_proj.weight", "indexer.k_proj.weight", "indexer.q_norm.weight", "indexer.k_norm.weight",
]


# ---------------------------------------------------------------- the dequantized weights

def _flat(t) -> np.ndarray:
    """The tensor's raw bytes as uint8 (t.data is a memmap over the shard)."""
    return np.frombuffer(bytes(t.data), dtype=np.uint8)


def load_weight(t) -> np.ndarray:
    """One GGUF tensor as float64 in LOGICAL order: the last axis varies fastest, i.e. the flat
    dequantized data reshaped reversed(t.shape).  A 2-D [in, out] weight becomes [out, in]; a 3-D
    [in, out, experts] becomes [experts, out, in]."""
    ty = t.tensor_type.name
    raw = _flat(t)
    if ty == "F32":
        flat = np.frombuffer(raw, dtype=np.float32)
    elif ty == "BF16":
        flat = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    elif ty == "F16":
        flat = raw.view(np.float16)
    else:
        flat = np.asarray(gguf_dequantize(raw, getattr(QT, ty)), dtype=np.float32)
    flat = flat.astype(np.float64)
    if not np.isfinite(flat).all():
        raise RuntimeError(f"{t.name}: the dequantized weights are not finite")
    return flat.reshape(tuple(reversed([int(s) for s in t.shape])))


def load_block(gguf_path: str, prefix: str = "blk.40.") -> dict:
    """blk.40's tensors (and only those) from one shard, as {suffix: logical float64 array}."""
    from strata_gguf import GGUFReader
    reader = GGUFReader(gguf_path)
    out = {}
    for t in reader.tensors:
        if t.name.startswith(prefix):
            out[t.name[len(prefix):]] = load_weight(t)
    missing = [s for s in MTP_TENSORS if s not in out]
    if missing:
        raise RuntimeError(f"{gguf_path}: {prefix} is missing {len(missing)} tensors, e.g. {missing[0]} "
                           "- is this the shard that carries the MTP block?")
    return out


def load_token_rows(gguf_path: str, tokens) -> np.ndarray:
    """The embedding rows of `tokens` from token_embd.weight, [len(tokens), N_EMBD] float64.  Only the
    needed IQ4_NL blocks are dequantized (the table is half a GB); rows are contiguous along dim 0."""
    from strata_gguf import GGUFReader
    reader = GGUFReader(gguf_path)
    t = next((t for t in reader.tensors if t.name == "token_embd.weight"), None)
    if t is None:
        raise RuntimeError(f"{gguf_path}: no token_embd.weight")
    shape = [int(s) for s in t.shape]              # [N_EMBD, vocab]
    if shape[0] != N_EMBD:
        raise RuntimeError(f"token_embd.weight has shape {shape}, expected [{N_EMBD}, vocab]")
    rows = np.empty((len(tokens), N_EMBD), dtype=np.float64)
    ty = t.tensor_type.name
    if ty not in ROW_BLOCK:
        raise RuntimeError(f"token_embd.weight is {ty}; this fixture dequantizes block rows for "
                           f"{sorted(ROW_BLOCK)} only")
    vals, byt = ROW_BLOCK[ty]
    if N_EMBD % vals:
        raise RuntimeError(f"token_embd rows are not a whole number of {ty} blocks")
    for i, tok in enumerate(tokens):
        lo, hi = tok * N_EMBD, (tok + 1) * N_EMBD
        raw = _flat(t)[(lo // vals) * byt : (hi // vals) * byt]
        rows[i] = np.asarray(gguf_dequantize(raw, getattr(QT, ty)), dtype=np.float64)
    if not np.isfinite(rows).all():
        raise RuntimeError("token_embd rows are not finite")
    return rows


# ---------------------------------------------------------------- the block's primitives

def silu(x):
    return x / (1.0 + np.exp(-x))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def rms_norm(x, gamma, eps: float = EPS, per_stream: bool = True):
    """x [..., n] against gamma [..., n] (or a flat [hc*n] when per_stream).  Per stream: one RMS over
    the last axis of EACH stream separately - the ggml_rms_norm reduction over ne00 with ne00 = n_embd
    (gr.cu's gr_norm_kernel does the same).  gamma is used as-is: the converter folded +1 in."""
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return x / np.sqrt(ms + eps) * gamma


def rope_neox(x, pos: int, n_rot: int = N_ROT, base: float = FREQ_BASE):
    """x [..., head_dim], NEOX partial rope: pair (i, i + n_rot/2) rotates by pos * base^(-2i/n_rot),
    built in float64 like the engine's rope table (rope.cu:48); the tail past n_rot passes through."""
    half = n_rot // 2
    inv = base ** (-2.0 * np.arange(half, dtype=np.float64) / n_rot)
    ang = pos * inv
    c, s = np.cos(ang), np.sin(ang)
    # BOTH halves are computed before either is written: x[..., :half] and x[..., half:n_rot] are
    # views into x, and an in-place write to the a-half would feed the rotated values to the
    # b-half's `a * s` (the aliasing that made the first golden's b-side wrong)
    a, b = x[..., :half], x[..., half:n_rot]
    na = a * c - b * s
    nb = a * s + b * c
    x = x.copy()
    x[..., :half] = na
    x[..., half:n_rot] = nb
    return x


def hc_gamma(flat_gamma: np.ndarray) -> np.ndarray:
    """The flat [hc_dim] gamma as [hc, N_EMBD]: stream-major (r = s*N_EMBD + d), the layout gr.cu indexes
    (w_norm[c*n_embd + d]) and GGUF's dim-0-contiguous order give under create_tensor({n_embd, hc})."""
    return flat_gamma.reshape(HC, N_EMBD)


def hc_mix(res, norm_flat, down, up, down_inject=None, inject_scale: bool = True):
    """One hyper-connection mixer, mainline build_hc_mix, for one token column.

    res [HC, N_EMBD]; norm_flat [HC_DIM]; down [HC_LR, HC_DIM] (logical [out, in]); up [HC_DIM, HC_LR];
    down_inject [HC_LR + HC, HC_DIM] when the file fuses the two (it does for blk.40): the first HC_LR
    rows are `down`, the last HC rows are `inject`, one matmul, both halves scaled by 1/hc before the
    split.  Returns (mixed [N_EMBD], inject [HC] or None)."""
    gamma = hc_gamma(norm_flat)
    xn = rms_norm(res, gamma)                       # per-stream RMS, gamma as-is
    xn_flat = xn.reshape(-1)
    if down_inject is not None:
        lo_inject = down_inject @ xn_flat
        if inject_scale:
            lo_inject = lo_inject / HC                       # both halves, before the split
        lo = silu(lo_inject[:HC_LR])
        inject = lo_inject[HC_LR:]
    else:
        lo = silu((down @ xn_flat) / HC if inject_scale else down @ xn_flat)
        inject = None
    gate = up @ lo
    gated = xn_flat * sigmoid(gate)
    mixed = gated.reshape(HC, N_EMBD).mean(axis=0)
    return mixed, inject


def hc_combine(res, block_out, inject):
    """mainline build_hc_combine: every stream adds the same block output, scaled by 2*sigmoid(inject)."""
    w = 2.0 * sigmoid(inject)
    return res + block_out[None, :] * w[:, None]


def topk_renorm(p: np.ndarray, k: int = TOP_K):
    """Softmax over ALL experts, then the top-k by value with ties by index (a stable descending
    argsort), then renormalised over the selected - the engine's router (layer.cpp:421, router_top10)."""
    order = np.argsort(-p, kind="stable")[:k]
    w = p[order] / p[order].sum()
    return order, w


def moe_block(x, W: dict, store: dict | None = None, step: str = ""):
    """The block's MoE: softmax-top-8 routed experts + the sigmoid-gated shared expert."""
    logits = W["ffn_gate_inp.weight"] @ x
    p = np.exp(logits - logits.max())
    p = p / p.sum()
    ids, w = topk_renorm(p)

    routed = np.zeros(N_EMBD, dtype=np.float64)
    for e, we in zip(ids, w):
        g = W["ffn_gate_exps.weight"][e] @ x
        u = W["ffn_up_exps.weight"][e] @ x
        routed += we * (W["ffn_down_exps.weight"][e] @ (silu(g) * u))

    sg = W["ffn_gate_inp_shexp.weight"] @ x
    shared_gate = float(sigmoid(sg))
    g = W["ffn_gate_shexp.weight"] @ x
    u = W["ffn_up_shexp.weight"] @ x
    shared = shared_gate * (W["ffn_down_shexp.weight"] @ (silu(g) * u))

    if store is not None:
        store[f"{step}moe_logits"] = logits
        store[f"{step}moe_p"] = p
        store[f"{step}moe_ids"] = ids.astype(np.int32)
        store[f"{step}moe_weights"] = w
        store[f"{step}moe_routed"] = routed
        store[f"{step}moe_shared_gate"] = np.array([shared_gate])
        store[f"{step}moe_shared"] = shared
    return routed + shared


def attention(mixed, kv, pos: int, W: dict, store: dict | None = None, step: str = ""):
    """The block's full attention for one token, DENSE over every cell of the draft's own K/V cache
    (mtp.hpp: the draft layer's contract; identical to the indexer's selection below its top-k).
    Returns the block output [N_EMBD]; appends the current cell to `kv`."""
    q_full = W["attn_q.weight"] @ mixed                          # [2*HEAD_DIM*N_HEAD]
    qg = q_full.reshape(N_HEAD, 2 * HEAD_DIM)
    q = qg[:, :HEAD_DIM].copy()
    gate = qg[:, HEAD_DIM:].copy()                               # the SECOND half of each head's block
    q = rms_norm(q, W["attn_q_norm.weight"][None, :])            # per-head RMS over HEAD_DIM

    k = (W["attn_k.weight"] @ mixed).reshape(N_KV, HEAD_DIM)
    k = rms_norm(k, W["attn_k_norm.weight"][None, :])
    v = (W["attn_v.weight"] @ mixed).reshape(N_KV, HEAD_DIM)

    q = rope_neox(q, pos)
    k = rope_neox(k, pos)

    kv.append((k, v))
    group = N_HEAD // N_KV
    n_cells = len(kv)
    scores = np.empty((N_HEAD, n_cells), dtype=np.float64)
    for h in range(N_HEAD):
        g = h // group
        for j, (kj, _) in enumerate(kv):
            scores[h, j] = float(q[h] @ kj[g]) * KQ_SCALE
    scores = scores - scores.max(axis=1, keepdims=True)
    p = np.exp(scores)
    p = p / p.sum(axis=1, keepdims=True)

    ctx = np.zeros((N_HEAD, HEAD_DIM), dtype=np.float64)
    for h in range(N_HEAD):
        g = h // group
        for j, (_, vj) in enumerate(kv):
            ctx[h] += p[h, j] * vj[g]
    ctx *= sigmoid(gate)

    if store is not None:
        store[f"{step}attn_q_full"] = q_full
        store[f"{step}attn_q"] = q
        store[f"{step}attn_gate"] = gate
        store[f"{step}attn_k"] = k
        store[f"{step}attn_v"] = v
        store[f"{step}attn_scores"] = scores
        store[f"{step}attn_p"] = p
        store[f"{step}attn_ctx"] = ctx
    return W["attn_output.weight"] @ ctx.reshape(-1)


def mtp_step(e, h, kv, pos: int, W: dict, store: dict, step: str, rivals: bool = False):
    """One graph_mtp step.  e [N_EMBD] the next token's embedding, h [HC, N_EMBD] the hc state (flat
    [HC_DIM] with r = s*N_EMBD + d on entry), kv the draft cache (appended in place).  Returns
    (h_next [HC_DIM], t_embd [N_EMBD])."""
    h2 = h.reshape(HC, N_EMBD)

    # the fusion: per-stream hnorm, the enorm RMS'd once and repeated over the streams, eh_proj per stream
    h_norm = rms_norm(h2, hc_gamma(W["nextn.hnorm.weight"]))
    e_norm = rms_norm(e, W["nextn.enorm.weight"])
    res = np.empty((HC, N_EMBD), dtype=np.float64)
    eh = W["nextn.eh_proj.weight"]                             # [N_EMBD, 2*N_EMBD]
    eh_e, eh_h = eh[:, :N_EMBD], eh[:, N_EMBD:]
    for s in range(HC):
        res[s] = eh_e @ e_norm + eh_h @ h_norm[s]

    # attention hyper-connection -> attention -> combine
    mixed, inject = hc_mix(res, W["hc_attn_norm.weight"], None, W["hc_attn_up.weight"],
                           down_inject=W["hc_attn_down_inject.weight"])
    store[f"{step}h_norm"] = h_norm.reshape(-1)
    store[f"{step}e_norm"] = e_norm
    store[f"{step}eh_proj"] = res.reshape(-1)
    store[f"{step}attn_xn"] = (rms_norm(res, hc_gamma(W["hc_attn_norm.weight"]))).reshape(-1)
    block_out = attention(mixed, kv, pos, W, store, step)
    store[f"{step}attn_mixed"] = mixed
    store[f"{step}attn_inject"] = inject
    store[f"{step}attn_block_out"] = block_out
    res = hc_combine(res, block_out, inject)

    # MoE hyper-connection -> MoE -> combine
    mixed, inject = hc_mix(res, W["hc_ffn_norm.weight"], None, W["hc_ffn_up.weight"],
                           down_inject=W["hc_ffn_down_inject.weight"])
    store[f"{step}ffn_xn"] = (rms_norm(res, hc_gamma(W["hc_ffn_norm.weight"]))).reshape(-1)
    block_out = moe_block(mixed, W, store, step)
    store[f"{step}ffn_mixed"] = mixed
    store[f"{step}ffn_inject"] = inject
    store[f"{step}ffn_block_out"] = block_out
    res = hc_combine(res, block_out, inject)

    # the next draft step reads this residual as its h; the head mixer reads the same flat residual
    h_next = res.reshape(-1)
    store[f"{step}h_next"] = h_next
    t_embd, _ = hc_mix(res, W["nextn.hc_head_norm.weight"], W["nextn.hc_head_down.weight"],
                       W["nextn.hc_head_up.weight"])
    store[f"{step}head_mixed"] = t_embd
    return h_next, t_embd


# ---------------------------------------------------------------- the rival readings

def rival_checks(W: dict, e, h0, pos: int):
    """Each rival re-runs one stage of step 0 the WRONG way and must differ MATERIALLY from the right
    reading - a transcription that silently agrees with a wrong reading fails here, not in the field.
    h0 is the seeded state step 0 started from."""
    h2 = h0.reshape(HC, N_EMBD)
    gamma = hc_gamma(W["nextn.hnorm.weight"])
    h_norm = rms_norm(h2, gamma)
    e_norm = rms_norm(e, W["nextn.enorm.weight"])

    def rel(a, b):
        scale = max(float(np.abs(a).max()), float(np.abs(b).max()), 1e-12)
        return float(np.abs(a - b).max()) / scale

    rivals = {}

    # 1. gamma stream-interleaved instead of stream-major
    g_bad = W["nextn.hnorm.weight"].reshape(N_EMBD, HC).T.reshape(HC, N_EMBD)
    rivals["gamma_interleaved"] = rel(rms_norm(h2, g_bad), h_norm)

    # 2. the gamma unfolded (+1), the pre-conversion convention
    rivals["gamma_unfolded"] = rel(rms_norm(h2, (1.0 + gamma)), h_norm)

    # 3. one RMS over all four streams (Flash-Next's default), not per stream
    flat = h2.reshape(-1)
    one = flat / np.sqrt(np.mean(flat * flat) + EPS)
    rivals["hnorm_all_streams"] = rel(one.reshape(HC, N_EMBD), h_norm)

    # 4. eh_proj input [h ; e] instead of [e ; h]
    eh = W["nextn.eh_proj.weight"]
    res_bad = np.empty((HC, N_EMBD))
    for s in range(HC):
        res_bad[s] = eh[:, N_EMBD:] @ e_norm + eh[:, :N_EMBD] @ h_norm[s]
    res_ok = np.empty((HC, N_EMBD))
    for s in range(HC):
        res_ok[s] = eh[:, :N_EMBD] @ e_norm + eh[:, N_EMBD:] @ h_norm[s]
    rivals["eh_proj_order"] = rel(res_bad, res_ok)

    # 5. down_inject rows reversed: inject first, down after (compare the inject rows the two ways)
    di = W["hc_attn_down_inject.weight"]
    xn = rms_norm(res_ok, hc_gamma(W["hc_attn_norm.weight"])).reshape(-1)
    li = di @ xn / HC
    rivals["down_inject_reversed"] = rel(silu(li[:HC]), silu(li[HC_LR:]))

    # 6. the inject rows without the 1/hc scale
    rivals["inject_no_scale"] = rel(li[HC_LR:], li[HC_LR:] * HC)

    # 7. the combine's 2*sigmoid without the 2
    inj = li[HC_LR:]
    rivals["combine_no_double"] = rel(2.0 * sigmoid(inj), sigmoid(inj))

    # 8. the attention gate from the FIRST half of each head's q block
    qg = (W["attn_q.weight"] @ (res_ok.mean(axis=0))).reshape(N_HEAD, 2 * HEAD_DIM)
    rivals["gate_first_half"] = rel(qg[:, :HEAD_DIM], qg[:, HEAD_DIM:])

    # 9. adjacent rope pairs instead of NEOX
    q = rms_norm(qg[:, :HEAD_DIM].copy(), W["attn_q_norm.weight"][None, :])
    half = N_ROT // 2
    inv = FREQ_BASE ** (-2.0 * np.arange(half) / N_ROT)
    ang = pos * inv
    c, s = np.cos(ang), np.sin(ang)
    x = q.copy()
    for i in range(half):                        # adjacent (2i, 2i+1) - the rival
        a0 = x[..., 2 * i].copy()                # copies: the in-place writes below must not feed
        a1 = x[..., 2 * i + 1].copy()            # rotated scalars back into the pair (the aliasing)
        x[..., 2 * i] = a0 * c[i] - a1 * s[i]
        x[..., 2 * i + 1] = a0 * s[i] + a1 * c[i]
    rivals["rope_adjacent"] = rel(x, rope_neox(q, pos))

    bad = {k: v for k, v in rivals.items() if v < 1e-3}
    return rivals, bad


# ---------------------------------------------------------------- the golden writer

FNV_OFFSET = 0xcbf29ce484222325
FNV_PRIME = 0x100000001b3


def fnv1a64(data: bytes) -> str:
    h = FNV_OFFSET
    for b in data:
        h ^= b
        h = (h * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def write_golden(out: Path, steps: list, manifest: dict):
    out.mkdir(parents=True, exist_ok=True)
    lines = ["# tools/mtp_fixture.py - the qwen4exp MTP block (blk.40) golden, float64 blobs + digests",
             "# digests are FNV-1a-64 of the stage's float32-rounded bytes: a determinism record for the",
             "# FIXTURE, not a parity target for the engine's float32 kernels (their accumulation order",
             "# differs); the C++ parity test holds to the .f64 blobs with per-stage tolerances.",
             "# meta: " + json.dumps(manifest, sort_keys=True)]
    for step, store in steps:
        for name in sorted(store):
            arr = np.ascontiguousarray(store[name], dtype=np.float64)
            path = out / f"{name}.f64"
            arr.tofile(path)
            digest = fnv1a64(arr.astype(np.float32).tobytes())
            lines.append(f"{step} {name} {arr.size} {digest}")
    (out / "manifest.txt").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gguf", required=True, help="a shard of the model (the one carrying blk.40)")
    ap.add_argument("--out", default=None, help="write the golden blobs + manifest here")
    ap.add_argument("--seed", type=int, default=0x57A7A4, help="the state RNG seed (RandomState)")
    ap.add_argument("--pos0", type=int, default=7, help="the first draft step's rope position")
    ap.add_argument("--tokens", type=int, nargs=2, default=None, metavar=("T0", "T1"),
                    help="the two draft tokens' ids (default: seeded from --seed)")
    ap.add_argument("--no-check", action="store_true", help="skip the rival-reading checks")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    if not os.path.exists(args.gguf):
        sys.stderr.write(f"mtp_fixture: no such file: {args.gguf}\n")
        return 2

    W = load_block(args.gguf)
    rng = np.random.RandomState(args.seed)
    tokens = args.tokens if args.tokens is not None else rng.randint(1, 248320, size=2).tolist()
    e_rows = load_token_rows(args.gguf, tokens)

    # the synthetic hc state: unit-variance per element, so each stream's RMS is ~1 - the block's outputs
    # are scale-free in h (everything downstream goes through a norm), so the seed fixes the golden and
    # the magnitude does not matter.
    h = rng.standard_normal(HC_DIM)
    h_init = h.copy()

    stores, kv = [], []
    for i in range(2):
        store = {}
        h, t_embd = mtp_step(e_rows[i].copy(), h, kv, args.pos0 + i, W, store, f"step{i}")
        stores.append((f"step{i}", store))
        if not args.quiet:
            print(f"step{i}: |h_next|_rms={np.sqrt(np.mean(h**2)):.4f}  |t_embd|_rms={np.sqrt(np.mean(t_embd**2)):.4f}"
                  f"  kv_cells={len(kv)}")

    all_store = {f"{s}.{k}": v for s, st in stores for k, v in st.items()}
    nonfinite = [k for k, v in all_store.items() if not np.isfinite(v).all()]
    if nonfinite:
        sys.stderr.write(f"mtp_fixture: non-finite stages: {nonfinite[:5]}\n")
        return 1

    if not args.no_check:
        rivals, bad = rival_checks(W, e_rows[0].copy(), h_init, args.pos0)
        for name, r in sorted(rivals.items()):
            print(f"rival {name:22s} rel-diff {r:.3e}")
        if bad:
            sys.stderr.write(f"mtp_fixture: rival readings did NOT differ materially: {sorted(bad)}\n")
            return 1

    manifest = {
        "generator": "tools/mtp_fixture.py",
        "gguf": os.path.basename(args.gguf),
        "gguf_bytes": os.path.getsize(args.gguf),
        "seed": args.seed,
        "tokens": tokens,
        "pos0": args.pos0,
        "eps": EPS, "n_rot": N_ROT, "freq_base": FREQ_BASE, "kq_scale": KQ_SCALE,
        "geometry": {"n_embd": N_EMBD, "hc": HC, "hc_lr": HC_LR, "n_head": N_HEAD, "n_head_kv": N_KV,
                     "head_dim": HEAD_DIM, "n_expert": N_EXPERT, "top_k": TOP_K, "n_ff": N_FF},
    }
    if args.out:
        out = Path(args.out)
        write_golden(out, stores, manifest)
        # the inputs too, as blobs: the C++ parity test replays THESE rows, because replaying numpy's
        # RandomState in C++ would be a second transcription of the same seed - the test compares the
        # forward, not the RNG.  The manifest lines carry the tokens and pos0 in plain text.
        np.asarray(tokens, dtype=np.int32).tofile(out / "input_tokens.i32")
        np.ascontiguousarray(h_init, dtype=np.float64).tofile(out / "input_h.f64")
        with open(out / "manifest.txt", "a") as f:
            f.write(f"input tokens {tokens[0]} {tokens[1]}\ninput pos0 {args.pos0}\n")
        print(f"golden written to {args.out} ({len(all_store)} stage blobs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())