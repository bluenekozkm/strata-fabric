"""tools/sfarbic_fixture.py - a tiny synthetic GGUF for tools/test_sfarbic.py: the whole sfarbic path (trunk
geometry, fused tensors, mixed expert formats, a PLE table to drop, an in-file MTP block to drop, a tokenizer)
in a few megabytes, so the tests need no 40 GB download and no GPU.

    python tools/sfarbic_fixture.py --out /tmp/fixture.gguf

What it carries (arch qwen4exp, 3 trunk layers + 1 MTP block, 8 experts, n_embd 256, expert width 512):

  * geometry keys trunk_geometry reads: embedding_length, block_count, nextn_predict_layers, ssm.state_size /
    group_count / time_step_rank, hyper_connection.count / low_rank;
  * the fused tensors the packer splits: attn_qkv_gate (Q8_0), hc_attn_down_inject (BF16), ssm_beta_alpha
    (F32 whose values are exactly BF16 - the exact-conversion path);
  * dense floats in every index kind: BF16 routers/norms-as-stored (kind 4), F32 norms (kind 2), ple_conv1d
    F32 -> kind 3 (the loader narrows to F16), NVFP4 .scale tensors (F32, dense kind 2);
  * native (quantized) tensors: the attention projections, ssm_out, token_embd/output;
    blk.1.ple_key is BF16 in the arena, as in the real files (the engine's arena loader refuses a shape-only row
    under --sfarbic);
  * experts: layer 0 Q2_0 gate/up + IQ4_NL down, layer 1 IQ2_XS gate/up + IQ4_NL down, layer 2 NVFP4 gate/up
    (+ .scale tensors) + Q8_0 down - the NVFP4 tail path;
  * per_layer_token_embd.weight (the PLE table: sfarbic must drop it) and a full blk.3 (the MTP drafter: out
    of the trunk, out of sfarbic);
  * a gpt2 byte-level-BPE tokenizer (single-byte tokens + a few merges + specials + a chat template), the way
    tools/strata_tokenizer.extract reads one.

The blocks are synthetic like tools/iq_fixture.py's: sane scales, seeded-random index bytes, dequantizable by
the repo's own quantizers.  Generation is deterministic (one seed).
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "third_party" / "strata-gguf-py"))
from gguf.constants import GGMLQuantizationType as QT  # noqa: E402
from gguf.quants import quantize as gq, dequantize as gdq  # noqa: E402
from gguf.gguf_writer import GGUFWriter  # noqa: E402
import strata_quant_tables as _T  # noqa: E402  (the IQ2_XS grid / sign table, the NVFP4 and IQ4_NL kvalues)

ARCH = "qwen4exp"
N_EMBD, N_FFX = 256, 512          # the expert width
N_EXPERT = 8
TRUNK, MTP = 3, 1                 # block_count = TRUNK + MTP; the MTP block is the drafter iq_pack drops
STATE, GROUPS, VHEADS = 64, 2, 4  # ssm.state_size / group_count / time_step_rank: conv = 512, value = 256
HC, HC_LR = 4, 8                  # hyper_connection.count / low_rank
CONV, VALUE = 2 * STATE * GROUPS + STATE * VHEADS, STATE * VHEADS
VOCAB = 300


def q2_0_blocks(x: np.ndarray) -> np.ndarray:
    """float32 (..., n), n % 64 == 0 -> Q2_0 blocks (18 B: an fp16 scale, then 16 B of 2-bit indices; the
    dequantized value of index q is (q - 1) * d, tools/strata_quants.py's _q2_0).  The repo has no Q2_0
    quantizer (iq_fixture's codec came from a tools/gguf_writer.py this slim tree does not carry), so the
    fixture quantizes the obvious way: nearest index against a fixed scale."""
    blocks = np.asarray(x, np.float32).reshape(-1, 64)
    d = np.float16(0.25)
    q = np.clip(np.rint(blocks / np.float32(d)) + 1, 0, 3).astype(np.uint8)
    packed = (q[:, 0::4] | (q[:, 1::4] << np.uint8(2)) | (q[:, 2::4] << np.uint8(4))
              | (q[:, 3::4] << np.uint8(6))).astype(np.uint8)
    out = np.empty((blocks.shape[0], 18), np.uint8)
    out[:, 0:2] = np.frombuffer(d.tobytes(), dtype=np.uint8)
    out[:, 2:] = packed
    return out


def iq4_nl_rows(x: np.ndarray) -> np.ndarray:
    """float32 (..., 32k) -> IQ4_NL blocks (18 B: fp16 scale + 16 B of 4-bit indices into the kvalues; the low
    nibble of byte j is index j, the high nibble index j + 16 - tools/strata_quants.py's _iq4_nl)."""
    x = np.asarray(x, np.float32)
    bs = x.reshape(-1, 32)
    amax = np.abs(bs).max(axis=1)
    d = np.where(amax > 0, amax / 113.0, 1e-4).astype(np.float16)
    kv = np.frombuffer(_T.KVALUES_IQ4NL, dtype=np.int8).astype(np.float32)
    idx = np.abs(bs[:, :, None] - d.astype(np.float32)[:, None, None] * kv).argmin(axis=2).astype(np.uint8)
    out = np.empty((bs.shape[0], 18), np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = idx[:, :16] | (idx[:, 16:] << np.uint8(4))
    return out.reshape(*x.shape[:-1], -1)


def iq2_xs_rows(x: np.ndarray) -> np.ndarray:
    """float32 (..., 256k) -> IQ2_XS blocks (74 B: fp16 d, 32 uint16 - 9-bit grid index | 7-bit sign index -
    8 scale bytes, two 4-bit scales each; tools/strata_quants.py's _iq2_xs).  Per 8-value slot the grid index
    and sign index are the brute-force best pair; the subblock scale is the least-squares fit."""
    x = np.asarray(x, np.float32)
    bs = x.reshape(-1, 256)
    n = bs.shape[0]
    grid = np.frombuffer(_T.IQ2XS_GRID, dtype=np.uint8).reshape(-1, 8).astype(np.float32)    # (512, 8)
    kb = np.frombuffer(_T.KSIGNS_IQ2XS, dtype=np.uint8)                                       # (128,)
    sgn = np.where(((kb[:, None] >> np.arange(8, dtype=np.uint8)) & 1) == 0, 1.0, -1.0).astype(np.float32)
    amax = np.abs(bs).max(axis=1)
    d = np.where(amax > 0, amax / (3.875 * 43.0), 1e-4).astype(np.float16)     # (0.5+15)*0.25 = 3.875, grid max 43
    df = d.astype(np.float32)
    u = bs.reshape(n, 32, 8)
    g2 = (grid * grid).sum(axis=1)                                              # (512,)
    out = np.empty((n, 74), np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(-1, 2)
    scales = np.empty((n, 16), np.uint8)
    for sb in range(16):
        # the two 8-value slots of this subblock: best (grid, sign) pair at the middle scale, then the scale fit
        slots = []
        for half in range(2):
            xh = u[:, sb * 2 + half, :]                                         # (n, 8)
            c = df * 2.125                                                      # (0.5 + 8) * 0.25
            a = np.einsum("nj,gj,sj->ngs", xh, grid, sgn, optimize=True)        # (n, 512, 128)
            err = (xh * xh).sum(1)[:, None, None] - 2 * c[:, None, None] * a \
                + (c * c)[:, None, None] * g2[None, :, None]
            flat = err.reshape(n, -1).argmin(axis=1)
            g, si = flat // 128, flat % 128
            gv = grid[g[:, None], np.arange(8)] * sgn[si[:, None], np.arange(8)]   # (n, 8)
            slots.append((g, si, xh, gv))
        gv = np.concatenate([s[3] for s in slots], axis=1)                      # (n, 16)
        xh = np.concatenate([s[2] for s in slots], axis=1)
        db = (xh * gv).sum(1) / (gv * gv).sum(1)
        scales[:, sb] = np.clip(np.rint(db / (0.25 * df) - 0.5), 0, 15).astype(np.uint8)
        for half, (g, si, _xh, _gv) in enumerate(slots):
            u16 = (g | (si.astype(np.uint32) << 9)).astype(np.uint16)
            out[:, 2 + (sb * 2 + half) * 2:4 + (sb *2 + half) * 2] = u16.view(np.uint8).reshape(-1, 2)
    out[:, 66:74] = scales[:, 0::2] | (scales[:, 1::2] << np.uint8(4))
    return out.reshape(*x.shape[:-1], -1)


def nvfp4_rows(x: np.ndarray, n_expert: int):
    """float32 (n_expert, ..., 64k) -> (NVFP4 blocks (36 B: 4 ue4m3 scales, one per 16 values, + 32 index bytes;
    tools/strata_quants.py's _nvfp4), the per-expert F32 scale).  One scale per expert, the way the engine's
    experts.bin tail carries it: every block of the expert uses it."""
    from gguf.quants import NVFP4
    x = np.asarray(x, np.float32)
    bs = x.reshape(-1, 64)
    bpe = bs.shape[0] // n_expert
    eamax = np.abs(x.reshape(n_expert, -1)).max(axis=1)
    ed = np.where(eamax > 0, eamax / 12.0, 1e-4)
    ebyte = NVFP4.fp32_to_ue4m3(ed)
    escale = NVFP4.ue4m3_to_fp32(ebyte).astype(np.float32)
    db = np.repeat(ebyte, bpe * 4)                      # one scale per 16-value group: every group of the expert
    ds = np.repeat(escale, bpe * 4)
    kv = np.frombuffer(_T.KVALUES_FP4, dtype=np.int8).astype(np.float32)
    groups = bs.reshape(-1, 16)
    idx = np.abs(groups[:, :, None] - ds[:, None, None].astype(np.float32) * kv).argmin(axis=2).astype(np.uint8)
    out = np.empty((bs.shape[0], 36), np.uint8)
    out[:, :4] = db.reshape(-1, 4)
    nib = idx.reshape(-1, 4, 16)
    out[:, 4:] = (nib[:, :, :8] | (nib[:, :, 8:] << np.uint8(4))).reshape(-1, 32)
    return out.reshape(*x.shape[:-1], -1), escale


def tokenizer():
    """(tokens, merges, token_types): byte-level BPE with one token per byte, a few merges, two specials."""
    from strata_tokenizer import BYTE_TO_UNICODE
    tokens, types = ["<|endoftext|>"], [3]
    for b in range(256):
        tokens.append(BYTE_TO_UNICODE[b])
        types.append(0)
    merges, seen = [], set(tokens)
    i = 0
    while len(tokens) < VOCAB - 2:
        # every pair of letters, in order: 676 combinations, enough for the merges the vocab needs
        left, right = chr(97 + i % 26), chr(97 + (i // 26) % 26)
        tok = left + right
        if tok not in seen:
            seen.add(tok)
            tokens.append(tok)
            types.append(0)
            merges.append("%s %s" % (left, right))
        i += 1
    for special in ("<|think|>", "<|tool_call|>"):
        tokens.append(special)
        types.append(4)
    return tokens, merges, types


def build(path, seed: int = 7, n_embd: int | None = None, n_ffx: int | None = None,
          n_expert: int | None = None, state: int | None = None, groups: int | None = None,
          vheads: int | None = None, hc_lr: int | None = None, n_head: int | None = None,
          n_head_kv: int | None = None, exp_used: int | None = None,
          trunk: int | None = None, mtp: int | None = None) -> pathlib.Path:
    """Write the fixture GGUF; return its path.  Deterministic for a given seed.

    The geometry arguments override the module defaults and pick the shape the fixture is written for.  The
    engine's kernels are compiled for one geometry (geometry.hpp's kCompiledGeometry: flash_next 2560/640/512, or
    q4_lite 2048/512/256 for the Qwen4-35B-A3B class), and read_geometry refuses a model whose keys differ, so an
    end-to-end run that actually executes the model needs a fixture at the compiled geometry.  trunk / mtp override
    the block counts: the engine's expert table is indexed by the COMPILED n_layers (q4_lite: 40), so an engine run
    needs trunk == that count (mtp=0, as the real model has no in-file MTP).  The defaults keep
    tools/test_sfarbic.py's tiny shape; the engine run passes the q4_lite values (n_embd=2048, n_ffx=512,
    n_expert=256, state=128, groups=16, vheads=32, hc_lr=256, trunk=40, mtp=0)."""
    G = globals()
    N_EMBD = n_embd if n_embd is not None else G["N_EMBD"]
    N_FFX = n_ffx if n_ffx is not None else G["N_FFX"]
    N_EXPERT = n_expert if n_expert is not None else G["N_EXPERT"]
    STATE = state if state is not None else G["STATE"]
    GROUPS = groups if groups is not None else G["GROUPS"]
    VHEADS = vheads if vheads is not None else G["VHEADS"]
    HC_LR = hc_lr if hc_lr is not None else G["HC_LR"]
    TRUNK = trunk if trunk is not None else G["TRUNK"]
    MTP = mtp if mtp is not None else G["MTP"]
    N_HEAD = n_head if n_head is not None else 16
    N_HEAD_KV = n_head_kv if n_head_kv is not None else 2
    EXP_USED = exp_used if exp_used is not None else 8
    rng = np.random.RandomState(seed)
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # use_temp_file: tensor data spills to a spooled disk file (past 256 MB) instead of accumulating in RAM, so a
    # wide fixture (256 experts at 2048x512) does not need tens of GB resident.  Byte-identical output: the same
    # tensor bytes with the same data-alignment padding, just streamed.
    w = GGUFWriter(path, ARCH, use_temp_file=True)

    def add_f32(name, arr):
        """F32 tensor: the bytes with their row structure kept, so the tensor directory gets [rows, cols]."""
        arr = np.ascontiguousarray(arr, np.float32)
        b = arr.view(np.uint8)
        w.add_tensor(name, b.reshape(-1) if arr.ndim == 1 else b.reshape(arr.shape[0], arr.shape[1] * 4),
                     raw_shape=None, raw_dtype=QT.F32)

    # ---- geometry: the full qwen4exp key set at the shape this fixture is written for.  read_geometry needs
    # embedding_length / expert_count / expert_used_count / attention.head_count / head_count_kv / block_count;
    # the rest default to the compiled geometry when absent, but the fixture writes them so the same file reads
    # the same on any build.  CONV / VALUE / HCD are derived exactly as the engine derives them.
    CONV = 2 * STATE * GROUPS + STATE * VHEADS          # ssm conv channels
    VALUE = STATE * VHEADS                              # ssm value dim (inner_size)
    HCD = HC * N_EMBD                                   # hyper-connection dim
    w.add_uint32("%s.embedding_length" % ARCH, N_EMBD)
    w.add_uint32("%s.block_count" % ARCH, TRUNK + MTP)
    w.add_uint32("%s.nextn_predict_layers" % ARCH, MTP)
    w.add_uint32("%s.expert_count" % ARCH, N_EXPERT)
    w.add_uint32("%s.expert_used_count" % ARCH, min(EXP_USED, N_EXPERT))
    w.add_uint32("%s.attention.head_count" % ARCH, N_HEAD)
    w.add_uint32("%s.attention.head_count_kv" % ARCH, N_HEAD_KV)
    w.add_uint32("%s.full_attention_interval" % ARCH, 4)
    w.add_uint32("%s.ssm.state_size" % ARCH, STATE)
    w.add_uint32("%s.ssm.group_count" % ARCH, GROUPS)
    w.add_uint32("%s.ssm.time_step_rank" % ARCH, VHEADS)
    w.add_uint32("%s.ssm.conv_kernel" % ARCH, 4)
    w.add_uint32("%s.ssm.inner_size" % ARCH, VALUE)
    w.add_uint32("%s.attention.key_length" % ARCH, 256)
    w.add_uint32("%s.rope.dimension_count" % ARCH, 64)
    w.add_uint32("%s.attention.indexer.head_count" % ARCH, 4)
    w.add_uint32("%s.attention.indexer.key_length" % ARCH, 128)
    w.add_uint32("%s.attention.indexer.top_k" % ARCH, 2048)
    w.add_uint32("%s.hyper_connection.count" % ARCH, HC)
    w.add_uint32("%s.hyper_connection.low_rank" % ARCH, HC_LR)
    w.add_uint32("%s.expert_feed_forward_length" % ARCH, N_FFX)
    w.add_uint32("%s.expert_shared_feed_forward_length" % ARCH, N_FFX)   # qwen4exp: equal to n_ff (the real GGUF writes it)
    tokens, merges, types = tokenizer()
    assert len(tokens) == VOCAB
    w.add_string("tokenizer.ggml.model", "gpt2")
    w.add_string("tokenizer.ggml.pre", "qwen35")
    w.add_array("tokenizer.ggml.tokens", tokens)
    w.add_array("tokenizer.ggml.merges", merges)
    w.add_array("tokenizer.ggml.token_type", types)
    w.add_uint32("tokenizer.ggml.eos_token_id", 0)
    w.add_string("tokenizer.chat_template",
                 "{% for m in messages %}{{ m.role }}: {{ m.content }}{% endfor %}")

    def add_q(name, arr, qtype):
        """Quantized tensor: the vendored quants' quantizers where they exist (Q8_0, BF16), the fixture's
        hand-rolled ones where they do not (IQ2_XS, IQ4_NL, NVFP4, Q2_0); raw uint8 blocks + the byte shape.
        F32 keeps its float bytes with the row structure (quantize returns float32, which a uint8 cast would
        truncate), so the tensor directory gets [rows, cols] exactly as add_f32 writes it."""
        arr = np.asarray(arr, np.float32)
        if qtype == QT.F32:
            b = arr.view(np.uint8)
            w.add_tensor(name, b.reshape(-1) if arr.ndim == 1 else b.reshape(arr.shape[0], arr.shape[1] * 4),
                         raw_shape=None, raw_dtype=QT.F32)
            return
        if qtype == QT.IQ4_NL:
            blocks = iq4_nl_rows(arr)
        elif qtype == QT.IQ2_XS:
            blocks = iq2_xs_rows(arr)
        else:
            blocks = gq(arr, qtype)
        w.add_tensor(name, np.ascontiguousarray(blocks, np.uint8), raw_shape=None, raw_dtype=qtype)

    def add_u8(name, arr_u8, qtype):
        w.add_tensor(name, np.ascontiguousarray(arr_u8, np.uint8), raw_shape=list(arr_u8.shape), raw_dtype=qtype)

    def rnd(*shape):
        return rng.standard_normal(shape).astype(np.float32) * 0.05

    # ---- the global tensors: token_embd / output (native Q8_0), the output hyper-connections, and the PLE
    # table (dropped by sfarbic).  Shapes mirror the real model; numpy (r, c) reads back as [c, r].
    add_q("token_embd.weight", rnd(VOCAB, N_EMBD), QT.Q8_0)
    add_q("output.weight", rnd(VOCAB, N_EMBD), QT.Q8_0)
    add_q("output_hc_down.weight", rnd(HC_LR, HCD), QT.BF16)
    add_q("output_hc_norm.weight", rnd(HCD), QT.F32)
    add_q("output_hc_up.weight", rnd(HCD, HC_LR), QT.BF16)
    add_q("per_layer_token_embd.weight", rnd(1024, N_EMBD), QT.IQ4_NL)

    # ---- one GDN layer (the real model's blk.0 tensor set) for each block (0..TRUNK+MTP-1)
    for l in range(TRUNK + MTP):
        p = "blk.%d." % l
        add_q(p + "attn_qkv_gate.weight", rnd(CONV + VALUE, N_EMBD), QT.Q8_0)   # fused: conv | value
        add_q(p + "ssm_conv1d.weight", rnd(CONV, 4), QT.F32)
        add_q(p + "ssm_a", rnd(VHEADS), QT.F32)
        add_q(p + "ssm_dt.bias", rnd(VHEADS), QT.F32)
        add_q(p + "ssm_norm.weight", rnd(STATE), QT.F32)
        beta = gdq(gq(rnd(VHEADS + VHEADS, N_EMBD), QT.BF16), QT.BF16).astype(np.float32)
        add_q(p + "ssm_beta_alpha.weight", beta, QT.F32)        # F32 whose values are exactly BF16
        add_q(p + "ssm_out.weight", rnd(N_EMBD, VALUE), QT.Q8_0)
        add_q(p + "hc_attn_down_inject.weight", rnd(HC_LR + HC, HCD), QT.BF16)  # fused: down | inject
        add_q(p + "hc_attn_norm.weight", rnd(HCD), QT.F32)
        add_q(p + "hc_attn_up.weight", rnd(HCD, HC_LR), QT.BF16)
        add_q(p + "hc_ffn_down_inject.weight", rnd(HC_LR + HC, HCD), QT.BF16)
        add_q(p + "hc_ffn_norm.weight", rnd(HCD), QT.F32)
        add_q(p + "hc_ffn_up.weight", rnd(HCD, HC_LR), QT.BF16)
        add_q(p + "ffn_gate_inp.weight", rnd(N_EXPERT, N_EMBD), QT.BF16)         # the router: BF16, dense kind 4
        # the shared-expert router gate is F32 in the real files but the engine runs it BF16; store values that are
        # exactly BF16-representable (the same trick ssm_beta_alpha uses) so no --compat-bf16 rounding is needed
        add_q(p + "ffn_gate_inp_shexp.weight",
              gdq(gq(rnd(N_EMBD), QT.BF16), QT.BF16).astype(np.float32), QT.F32)
        add_q(p + "ffn_gate_shexp.weight", rnd(N_FFX, N_EMBD), QT.Q8_0)
        add_q(p + "ffn_up_shexp.weight", rnd(N_FFX, N_EMBD), QT.Q8_0)
        add_q(p + "ffn_down_shexp.weight", rnd(N_EMBD, N_FFX), QT.Q8_0)
        if l % 4 == 3:       # a QSA layer (full_attention_interval 4): the real files split attention into
            # attn_q/k/v/output + norms and carry the indexer's two projections; the engine's QSA path (qsa_layer)
            # refuses a layer missing any of them.  head_dim = key_length = 256; q is n_head*2*head_dim wide (the
            # engine's q_full), k/v are n_head_kv*head_dim, output is [n_head*head_dim, n_embd].
            KL = 256                                     # attention.key_length (= head_dim)
            add_q(p + "attn_q.weight", rnd(N_EMBD, N_HEAD * 2 * KL), QT.Q8_0)
            add_q(p + "attn_k.weight", rnd(N_EMBD, N_HEAD_KV * KL), QT.Q8_0)
            add_q(p + "attn_v.weight", rnd(N_EMBD, N_HEAD_KV * KL), QT.Q8_0)
            add_q(p + "attn_output.weight", rnd(N_HEAD * KL, N_EMBD), QT.Q8_0)
            add_q(p + "attn_q_norm.weight", rnd(KL), QT.F32)
            add_q(p + "attn_k_norm.weight", rnd(KL), QT.F32)
            add_q(p + "indexer.k_proj.weight", rnd(N_EMBD, 128), QT.BF16)
            add_q(p + "indexer.q_proj.weight", rnd(N_EMBD, 4 * 128), QT.BF16)
            add_q(p + "indexer.k_norm.weight", rnd(128), QT.F32)
            add_q(p + "indexer.q_norm.weight", rnd(128), QT.F32)
        # experts: the format mix; the MTP block gets the plain Q2_0 trio (it leaves with the trunk).  IQ2_XS is
        # the brute-force one (a (n, 512, 128) intermediate per subblock), so it is only used where that fits in
        # memory: the tiny default fixture, not a 256-expert q4_lite one.
        xs_fits = (N_EXPERT * N_FFX * N_EMBD // 256) * 512 * 128 * 4 <= (32 << 30)
        if l == 0:
            gt, dt = QT.Q2_0, QT.IQ4_NL
        elif l == 1 and xs_fits:
            gt, dt = QT.IQ2_XS, QT.IQ4_NL
        elif l == 1:
            gt, dt = QT.Q2_0, QT.IQ4_NL
        elif l == 2:
            gt, dt = QT.NVFP4, QT.Q8_0
        else:
            gt, dt = QT.Q2_0, QT.Q2_0
        # experts are generated and quantized in chunks of experts so the float32 reference and the quantiser's
        # argmin intermediate never hold all of them at once.  At 256 experts x 2048x512 the IQ4_NL / NVFP4 search
        # alone is ~134 MB per expert, so the chunk size is chosen from the tensor width to keep that intermediate
        # under ~1.5 GB.  The quantised blocks are concatenated and written in one go; the chunk count does not
        # change the bytes (the float32 sequence is the same in C order, and the blocks are independent), so the
        # tiny default (one chunk) is byte-identical to before.
        q2_row = N_EMBD // 64 * 18

        def chunked(rows, cols, qtype):
            """(N_EXPERT, rows, cols) float32 -> quantised uint8 blocks (N_EXPERT, rows, -1) built in width-aware
            chunks, plus the per-expert NVFP4 scale (float32 (N_EXPERT,), or None for the other formats)."""
            per_expert = rows * cols * 128                     # the (n_blocks, 32, 32) argmin search, worst format
            chunk = max(1, min(64, (1500 << 20) // max(per_expert, 1)))
            parts, scs = [], []
            for s in range(0, N_EXPERT, chunk):
                m = min(chunk, N_EXPERT - s)
                x = rnd(m, rows, cols)
                if qtype == QT.Q2_0:
                    parts.append(q2_0_blocks(x.reshape(-1)).reshape(m, rows, cols // 64 * 18))
                elif qtype == QT.NVFP4:
                    b, sc = nvfp4_rows(x, m)
                    parts.append(b.reshape(m, rows, -1))
                    scs.append(sc)
                elif qtype == QT.IQ2_XS:
                    parts.append(iq2_xs_rows(x).reshape(m, rows, -1))
                elif qtype == QT.IQ4_NL:
                    parts.append(iq4_nl_rows(x).reshape(m, rows, -1))
                else:                                          # Q8_0 / BF16 through the vendored quantizer
                    parts.append(np.ascontiguousarray(gq(x, qtype), np.uint8).reshape(m, rows, -1))
            blocks = np.concatenate(parts, axis=0)
            return blocks, (np.concatenate(scs, axis=0) if scs else None)

        gb, gsc = chunked(N_FFX, N_EMBD, gt)
        add_u8(p + "ffn_gate_exps.weight", gb, gt)
        ub, usc = chunked(N_FFX, N_EMBD, gt)
        add_u8(p + "ffn_up_exps.weight", ub, gt)
        if gt == QT.NVFP4:
            # the ModelOpt scale tensors the NVFP4 tail is built from (tools/nvfp4_convert.py): the per-expert
            # F32 scale every block of the expert carries
            add_u8(p + "ffn_gate_exps.scale", gsc.view(np.uint8).reshape(N_EXPERT, 4), QT.F32)
            add_u8(p + "ffn_up_exps.scale", usc.view(np.uint8).reshape(N_EXPERT, 4), QT.F32)
        db, _ = chunked(N_EMBD, N_FFX, dt)
        add_u8(p + "ffn_down_exps.weight", db, dt)
        if l == 1:           # the six small PLE projections live under blk.1 in the real files
            # ple_key is BF16 in the arena, as in the real files (Q3_K -> BF16 with --compat-bf16): the engine's
            # arena loader refuses a shape-only (native raw) row under --sfarbic, and the real ple_key carries bytes
            add_q(p + "ple_key.weight", rnd(64, N_EMBD), QT.BF16)
            add_q(p + "ple_value.weight", rnd(64, N_EMBD), QT.BF16)
            add_f32(p + "ple_conv1d.weight", rnd(64))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="sfarbic_fixture.gguf")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    p = build(a.out, a.seed)
    print("sfarbic_fixture: %s (%.2f MiB, %d tensors)" % (p, p.stat().st_size / 2**20, _count(p)))
    return 0


def _count(path):
    sys.path.insert(0, str(ROOT / "tools"))
    import gguf_reader as G
    return len(G.GGUFFile(path).tensors)


if __name__ == "__main__":
    raise SystemExit(main())
