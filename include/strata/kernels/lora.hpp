// include/strata/kernels/lora.hpp - one LoRA adapter on the LM head's logits, the engine's side of llama.cpp's
// `--lora` / `--lora-scaled`.
//
// The adapter this supports carries exactly `output.weight.lora_a` and `output.weight.lora_b` (llama.cpp's
// layout: A is [n_embd, rank], B is [rank, n_vocab], both F16, GGUF order with dim 0 fastest).  The head's
// weights are quantized, so the update is NOT fused into them: it is a post-pass on the logits the head
// already produced,
//
//   logits[r, v] += scale * sum_j ( sum_k mixed[r, k] * A[k, j] ) * B[j, v]
//
// with `mixed` the head's input (the post-mixer F32 vector, n_embd) and scale the adapter's effective scale
// (adapter_scale * alpha / rank, llama.cpp's `get_scale`).  Both call sites - the solo decode's run_head and
// the verify window's head - have `mixed` on the device next to the logits, so the same two launches cover
// every path that produces final logits.  The MTP / DFlash2 draft heads are NOT adapters' targets: a draft
// verified against an adapted head only accepts fewer tokens, it never changes what is sampled.
//
// The tensors are uploaded exactly as the GGUF stores them (A: [j][k] with k contiguous, B: [v][j] with j
// contiguous), so the upload is two memcpys and no conversion.  Off unless an adapter is loaded; with one,
// the apply launches are captured into the window's graph like everything else there (the pointers are the
// uploaded tables and a scratch, fixed at upload).
#pragma once

#include "strata/kernels/window_limits.hpp"

#include <cstdint>
#include <string>

namespace strata::kernels {

struct Lora {
    const uint16_t* a = nullptr;   ///< device F16, n_embd * rank: A[k + n_embd * j] (the GGUF's own order)
    const uint16_t* b = nullptr;   ///< device F16, rank * n_vocab: B[j + rank * v] (the GGUF's own order)
    float* z = nullptr;            ///< device scratch: kWindowMaxT * rank F32, the A@mixed product
    int64_t n_embd = 0, rank = 0, n_vocab = 0;
    float scale = 0;               ///< the effective scale, folded into z at apply time
    bool loaded() const { return a != nullptr; }
};

/// The loaded adapter (empty until `lora_upload`).  The engine applies ONE adapter.
const Lora& lora();
bool lora_loaded();

/// Upload one adapter.  `a` and `b` are the two F16 tensors in the GGUF's own order (A: n_embd * rank,
/// B: rank * n_vocab); `scale` is the effective scale (adapter_scale * alpha / rank).  Refuses a second
/// upload: the engine applies one adapter, and a silent second one would be a different model.
bool lora_upload(const uint16_t* a, const uint16_t* b, int64_t n_embd, int64_t rank, int64_t n_vocab, float scale,
                 std::string& err);

/// A layer split: put the adapter's tables on the CURRENT device too (lora_apply uses the tables of the device
/// it runs on).  No-op without an adapter or when this device has them already.
bool lora_replicate(std::string& err);

/// `logits[r, :] += scale * (mixed[r, :] @ A) @ B` for the T rows.  `mixed` is T rows of n_embd F32 (row
/// stride `mixed_ld`), `logits` T rows of n_vocab F32 (row stride `logits_ld`).  No-op without an adapter;
/// T must be at most kWindowMaxT (the scratch's rows).  Both launches are capture-safe.
bool lora_apply(const float* mixed, float* logits, int T, int64_t mixed_ld, int64_t logits_ld, void* stream,
                std::string& err);

}  // namespace strata::kernels
