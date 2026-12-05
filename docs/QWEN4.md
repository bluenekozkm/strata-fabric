# Qwen4-35B-A3B

Qwen4-35B-A3B runs on Strata's engine and API server. The preview loads, and the whole path — chat, tool calls,
images, long prompts — is measured green on one card. One setting is off limits: **`--kv int8` produces NaN on this
model**. Use `--kv k8v4` (what the configs ship) or `--kv fp16`. See
[Warning: `--kv int8` produces NaN](#warning--kv-int8-produces-nan).

## The model

- Architecture `qwen4exp` — the same architecture string Qwen3.8-Flash-Next carries. 35B parameters, 3B active,
  plus a 20B n-gram embedding (PLE) table and a 2B MTP drafter block.
- 40 trunk layers, laid out 10 × (3 × Gated DeltaNet → MoE, 1 × Qwen Sparse Attention → MoE). 256 experts,
  8 routed + 1 shared.
- Every GGUF release carries one MTP block after the trunk (`blk.40`, `nextn_predict_layers = 1`). `--mtp auto`
  loads that block from the mmap'd shards as the draft — no separate pack needed. A standalone MTP GGUF works
  too: `--mtp FILE.gguf`.
- The engine's transcription of blk.40 is verified stage by stage against a float64 reference
  (`tools/mtp_fixture.py`; the test is `mtp_fixture_parity`, run it with `--gguf` and `--golden`): all 50
  stages agree within the measured tolerance and the router picks the same set of experts.
- The second shard of every release is the PLE n-gram table (11.5 GB, byte-identical across every quant). Pass it
  with `--ple-gguf`.
- Hidden 2048; 16 Q heads / 2 KV heads at head_dim 256; the indexer runs 4 query heads over a 2048-token selection
  budget. Native context 1,048,576 tokens; measured up to 262,144.
- The chat template wraps every assistant message in `{% generation %}...{% endgeneration %}`. The server renders
  that tag itself; any OpenAI- or Anthropic-compatible client works.

## Warning: `--kv int8` produces NaN

`--kv int8` ends every request whose prompt is longer than the engine's short-read threshold. Measured on a Radeon
RX 9070 XT (gfx1201), 16 GiB VRAM, HIP build, engine 0.1.60.1, `Qwen4-35B-A3B-UD-Q3_K_XL`:

| `--kv` | result |
|---|---|
| `int8` | NaN — every prompt past the short-read threshold, twice in a row, then a 503 |
| `fp16` | correct answers, zero non-finite lines |
| `k8v4` | correct answers, zero non-finite lines — the mode the configs ship |
| `q4_0` | not measured: the run was stopped for memory before it answered |
| `q4s` | not measured: the engine died at start (too little free VRAM for the prompt path) |
| `int8` + `STRATA_KV_ROT=1` | inconclusive: the engine never became ready (prompt buffers did not fit) |

The failure signature, from the engine log:

```
strata serve: non-finite logits (#879) in a prompt window at position 73 (row 0) ...
strata serve: after non-finite logits in a prompt window (#3465): this request reads its whole
prompt through the batched path, none of it through the verify windows ...
[strata] 503: the model's output became non-finite (NaN) twice in a row (#879)
```

- The failing position is `prompt_length - 4` every time: the tail window the `--spec 4` request reads last. Row 0
  is the trunk row, so the MTP drafts are not the cause.
- Short chat prompts (36–38 tokens) finish with coherent output. Prompts of 77, 176 and 301 tokens (the last one a
  640×400 image) and an 8926-token prompt all end NaN. The failure follows `int8` — not the context size, not
  `--kv-resident`, not the image path, not the tool template.
- Ruled out by measurement: the gfx12 exact switches (`STRATA_GFX12_DEFAULTS=0` turns all twelve off plus the
  matrix-core QSA scorer — still NaN), and KV streaming (the failure is identical with `--kv-resident` off).

Status: which kernel writes the non-finite values is not identified, and nothing proves the int8 KV quantization
itself is wrong — only that the int8 KV path ends the request. A fix is pending; until then do not run `--kv int8`
with this model.

Flash-Next runs `--kv int8` with the same flags and the same `head_dim` (256) and KV head count (2). The shapes
that differ are the ones `q4_lite` compiles for: hidden 2048 (vs 2560), hyper-connection low rank 256 (vs 320),
256 experts top-8 (vs 512 top-10), expert FF width 512 (vs 640).

## Download

Everything Strata needs is in `unsloth/Qwen4-35B-A3B-GGUF` (GGUF, architecture `qwen4exp`). The base weights in
safetensors are at `Qwen/Qwen4-35B-A3B`.

The measured file is UD-Q3_K_XL — 30.9 GB in two shards. Quants run from UD-IQ1_S (21.3 GB) to BF16 (113 GB); the
second shard is the same 11.5 GB PLE table in every one of them.

```sh
hf download unsloth/Qwen4-35B-A3B-GGUF \
    UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf \
    UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf \
    mmproj-BF16.gguf \
    --local-dir Qwen4-35B-A3B-GGUF
```

(`huggingface-cli download` is the same command under older `huggingface_hub` versions.)

| file | size | what it is |
|---|---|---|
| `UD-Q3_K_XL/...-00001-of-00002.gguf` | 19.4 GB | the quantized model (`--native`) |
| `UD-Q3_K_XL/...-00002-of-00002.gguf` | 11.5 GB | the PLE n-gram table (`--ple-gguf`); identical in every quant |
| `mmproj-BF16.gguf` | 0.9 GB | the image tower (optional; F16 and F32 variants too) |
| `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` | 2.0 GB | an optional standalone drafter (`--mtp FILE`); the measured run uses `--mtp auto`, the file's own `blk.40` |

## Build the engine

Qwen4's shape is not Flash-Next's, so the kernels must be compiled for the `q4_lite` geometry. A default build
(`prepare.py --build hip`, geometry `flash_next`) refuses the model at load with the metadata key that differs.
Configure CMake yourself:

```sh
cmake -S . -B build-q4 -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF \
    -DSTRATA_GEOMETRY=q4_lite \
    -DSTRATA_MMQ=OFF -DSTRATA_MMQ_KQUANTS=ON -DSTRATA_Q6K_EXPERTS=ON \
    -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PREFILL_MMQ=ON \
    -DCMAKE_HIP_ARCHITECTURES=gfx1201
cmake --build build-q4 --target strata
```

`gfx1201` is the measured card (Radeon RX 9070 XT); use your own architecture. With `STRATA_MMQ=OFF` the prompt's
K-quant experts read on Strata's own kernels, which is what the measured build does. On NVIDIA, swap the backend
flags for `-DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=<sm>` with the same `-DSTRATA_GEOMETRY=q4_lite`;
HIP is the backend the measurements were taken on. The family's other shapes live in
`include/strata/core/geometries/` (`q4_mid`, `q4_big`, `q4_deep` — synthetic targets for larger Qwen4 classes,
no published model yet).

## Build the pack

The pack holds the tokenizer, the native expert table and the dense tensors:

```sh
python3 tools/iq_pack.py \
    --gguf Qwen4-35B-A3B-GGUF/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf \
    --out ../Strata-data/packs/qwen4-35b-a3b
```

It writes `index.txt`, `native_experts.txt`, `dense.bin` and `conversions.json`, and exports `tokenizer/` from the
GGUF. Qwen4's vocabulary and merge list are byte-identical to Qwen3.8-Flash-Next's — `tools/qwen4_intake.py`
checks both hashes and reports what Strata would do with the files. Run it on the download folder first if you
like; it reads headers only, never weights.

The expert-cache profile ranks the (layer, expert) pairs `--expert-cache auto` fills VRAM with. Qwen4's shape is
40 layers × 256 experts:

```sh
python3 tools/make_profile.py TRACES... --n-layer 40 --n-expert 256 \
    --out ../Strata-data/packs/qwen4-35b-a3b/expert-profile.bin
```

Traces are optional — the engine's `--dump-routing` writes them; `--reorder` ranks the traces first, `--no-base`
drops the shipped base. The measured profile ranks all 10240 pairs.

`tools/strip_ple.py` is optional: it copies a package (a file or a split) into one file without the PLE table,
streaming, so no tensor is ever held whole in RAM. Run the result with `--no-ple`.

## Run

The measured engine flags:

```
--pack ../Strata-data/packs/qwen4-35b-a3b
--native <download>/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf
--ple-gguf <download>/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf
--expert-profile ../Strata-data/packs/qwen4-35b-a3b/expert-profile.bin
--expert-cache auto --prefill auto
--spec 4 --spec-min-p 0.5
--mtp auto
--max-context 262144
--kv k8v4
--mmap-experts
--vram-reserve-mib 3072
--kv-resident 20480 --resident-budget-gib 6
```

`--spec 4` sets the draft depth; `--mtp auto` makes the draft the file's own `blk.40` MTP block. Measured on the
RX 9070 XT (206-token prompt, 256 greedy tokens): 45.21 tok/s without MTP, 76.03 tok/s with `--mtp auto` —
1.68×, drafts accepted 99 of 141 (0.702), 1.63 tokens per round, the block 532 MiB of VRAM. A standalone MTP
GGUF (`--mtp FILE`) drafts from the same graph and gives the same draft tokens. `--kv k8v4` keeps K at 8 bits and
V as rotated Q4_0 — 816 B per cell, 23% less KV memory than int8. Do not use `--kv int8` (the warning above).

The API server spawns the engine from a config JSON:

```json
{
  "exe": "build-q4/strata",
  "args": ["--pack", "../Strata-data/packs/qwen4-35b-a3b", "...the flags above..."],
  "tokenizer": "../Strata-data/packs/qwen4-35b-a3b/tokenizer",
  "model_name": "qwen4-35b-a3b"
}
```

```sh
python3 serve/server.py --engine strata --config qwen4.json
```

It serves `/v1/chat/completions`, `/v1/messages` and `/v1/responses`; it binds to loopback unless you give it an
API key, and `--port N` picks the port. Point any OpenAI- or Anthropic-compatible client at it.

Images are optional. Build the tower — `-DSTRATA_VISION_HIP=ON -DSTRATA_VISION_HIP_ARCHS=gfx1201` with the same
HIP compiler the engine build uses, target `strata-vision-hip` (CPU-only without the flag) — download
`mmproj-BF16.gguf`, and add a `vision` section to the config (`exe`, `mmproj`, `model` = shard 1, `gpu`,
`max_tokens`, `threads`). The measured GPU tower uses 1014 MiB.

## Known limits

- `--kv int8`: NaN — see the warning above. Use `k8v4` or `fp16`.
- `--kv q4_0` and `--kv q4s`: not measured on this model (the runs stopped before answering).
- `int8` + `STRATA_KV_ROT=1`: inconclusive — the engine never became ready.
- The MTP block is measured from both sources: the file's own `blk.40` (`--mtp auto`) and a standalone MTP GGUF
  (`--mtp FILE`) — both load, draft and verify, and give the same draft tokens on the same prompt. With MTP the
  greedy output diverges from the no-MTP run at near-tie positions (the expert residency pattern differs — the
  engine's documented cache-parity noise); both outputs stay coherent.