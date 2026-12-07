# LoRA adapters on the LM head

This page is for people who want to steer a loaded model with a LoRA adapter instead of swapping the whole model.
Strata applies one adapter to the language-model head's logits. The flags, the file format and the limits are here;
the kernel and its measurements are in [DETAILS.md](DETAILS.md).

> **On this page:** [Using it](#using-it) · [The adapter file](#the-adapter-file) · [The scale](#the-scale) ·
> [What the engine does](#what-the-engine-does) · [Limits](#limits) · [On the server](#on-the-server)

## Using it

Two flags, the same ones llama.cpp uses:

```
--lora FILE                  the adapter, at scale 1
--lora-scaled FILE:SCALE     the adapter at your own scale
```

```sh
strata generate --model <model> --lora /path/to/adapter.gguf
strata generate --model <model> --lora-scaled /path/to/adapter.gguf:2.0
```

The engine log confirms what it loaded:

```
strata generate: LoRA adapter /path/to/adapter.gguf (rank 37, alpha 37, scale 1) on the LM head's logits
```

## The adapter file

A LoRA adapter GGUF in llama.cpp's format. The engine needs exactly two tensors, on the model's output head:

| Tensor                   | Shape            | Type | It is        |
| ------------------------ | ---------------- | ---- | ------------ |
| `output.weight.lora_a`   | `[n_embd, rank]` | F16  | the down projection |
| `output.weight.lora_b`   | `[rank, n_vocab]`| F16  | the up projection   |

The file must also carry `general.type = adapter`, `adapter.type = lora` and `general.architecture = qwen4exp`.
Shapes are in the GGUF's own order, dim 0 fastest. Any other target tensor is refused with its name; `*_norm.weight`
tensors are skipped, as in llama.cpp. An Alora adapter (`adapter.alora` non-zero) is refused; the engine applies
plain LoRA only.

## The scale

The effective scale is llama.cpp's rule:

```
SCALE * alpha / rank     when the file carries adapter.lora.alpha
SCALE                    otherwise
```

`--lora` is scale 1. `--lora-scaled FILE:2.0` sets `SCALE` to 2.0. `alpha` and `rank` come from the file, so the same
adapter reads the same at every scale you give it.

## What the engine does

The head's weights are quantized, so the adapter is not fused into them. It is a post-pass on the logits the head
already produced:

```
logits += scale * (mixed @ A) @ B        (in F32)
```

`mixed` is the head's input. The post-pass runs on every path that produces final logits - plain decode and the verify
window's head alike - and is captured into the window's graph like the rest of the head.

## Limits

- **One adapter.** A second `--lora` / `--lora-scaled`, or a comma-separated list, is refused at start-up, naming the
  count. The engine applies a single adapter; a silent second one would be a different model.
- **The head only.** The file must carry exactly `output.weight.lora_a` and `output.weight.lora_b`. Any other target
  tensor is refused with its name. An adapter for another architecture, or a non-`lora` adapter, is refused.
- **The draft heads do not get it.** MTP and DFlash2 draft from their own heads; a draft verified against an adapted
  head only accepts fewer tokens. It never changes what is sampled.
- **Session files do not record it.** An adapter changes what is computed next (the logits), not what the saved cells
  hold - the same reason sampling settings are not bound to a session file.

## On the server

Put the flags in the config's `"args"` (each option and its value its own quoted entry):

```json
"args": ["--lora", "/path/to/adapter.gguf"]
```

The adapter is loaded once, when the engine starts. Requests do not switch it.