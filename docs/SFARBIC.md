# The one-file model: sfarbic

A sfarbic is a whole model in ONE binary file: `model.sfarbic`. The engine maps it and reads tensors
straight from it. No GGUF beside it, no pack folder, no conversion or unpacking step at load time.
The experts are stored ONCE — that is the point.

```
python3 prepare.py --model IQ2_XS --sfarbic     # download, pack into one file, write the run config
```

The run config then starts the engine with `--sfarbic <file>` instead of `--pack` + `--native`.
Everything else stays as it is: the MTP draft is a separate download passed with `--mtp`, and vision
is unchanged.

## What is inside

Six sections, each starting at a 4096-aligned offset, listed in a 4096-byte header (magic
`SFARBIC\0`, version, flags, the section table, the file size, a fingerprint of the source shards):

| Section | What it holds |
| --- | --- |
| NATIVE | a complete self-contained GGUF v3: the model's metadata plus every tensor the engine reads natively (the quantized dense projections, `token_embd`, `output`). Raw GGUF bytes, verbatim from the shards. No experts, no PLE table. |
| INDEX | the pack's `index.txt`: one row per tensor, where it lives and in what kind. |
| DENSE | the small float tensors (routers, norms, scales), 64-byte aligned, in index order. |
| EXPERTS | the expert arena: every layer's `[gate | up | down]` blobs, one copy each. This is `experts.bin`, byte-identical. |
| TABLE | the expert table (`native_experts.txt`), with the Hadamard spec when the model needs one. |
| TOKEN | the tokenizer files (`vocab.json`, merges, the chat template), as length-prefixed blobs. |

The NATIVE section being a real GGUF means the engine's existing GGUF reader parses it with no new
format code — it just reads over a memory range instead of a path.

## Building one

From the model's GGUF shards, either entry point writes the same file:

```sh
python3 tools/iq_pack.py --gguf <model>-00001-of-00002.gguf --sfarbic model.sfarbic
python3 tools/sfarbic.py to-sfarbic --gguf <model>-00001-of-00002.gguf --out model.sfarbic
```

Both stream the shards with memmaps, one layer's expert blobs at a time; the whole model never sits
in RAM. The file is written under a `.part` name and renamed when complete. `prepare.py --sfarbic`
runs the first form into `data/packs/<tag>.sfarbic`.

The GGUF shards are the source. Once the sfarbic exists you can delete them — the file no longer
needs them.

## Checking and converting back

```sh
python3 tools/sfarbic.py inspect model.sfarbic     # sections, sizes, fingerprint
python3 tools/sfarbic.py to-gguf model.sfarbic --out DIR   # rebuild a GGUF
```

`to-gguf` writes the native tensors verbatim, the dense tensors in their stored type, and the expert
arena re-encoded as `blk.N.ffn_{gate,up,down}_exps` tensors. The result is repackable by
`tools/iq_pack.py` and loadable by the engine's `--native` path.

## How the engine reads it

```sh
strata --sfarbic model.sfarbic ...
```

One mapping supplies both families: the pack (index, dense arena, expert table) and the native GGUF.
`--pack` and `--native` still work; passing both families together is an error.

Two rules follow from the format:

- **No PLE table inside, but PLE is required.** The PLE table (`per_layer_token_embd.weight`) is not in
  the file, so `--ple-gguf` names the external one — required, exactly as with `--native`: a model
  without its PLE key is incomplete. The file itself carries the PLE key tensor and its post-ops
  natively; only the embedding table lives outside. Gyro models keep their n-gram PLE this way.
- **No MTP data inside.** The file carries the trunk only, like a pack. The MTP draft stays a separate
  manual download passed with `--mtp`, exactly as before.

## Storage math

With the GGUF + pack-folder setup the experts live TWICE: once inside the GGUF shards, once in
`experts.bin`. A sfarbic keeps the experts once and drops the GGUF's duplicate copies of the dense
floats the pack re-stores, plus the PLE table and the MTP block:

```
sfarbic ≈ GGUF − duplicated dense floats − PLE table − MTP block + tokenizer
```

Strictly less than GGUF + `experts.bin`, and one file to keep.
