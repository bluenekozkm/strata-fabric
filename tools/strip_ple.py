"""tools/strip_ple.py - copy a qwen4exp GGUF package (one file or a -NNNNN-of-NNNNN split) into a single GGUF
without the PLE n-gram table. It streams: the headers are parsed, tensor bytes go through a fixed-size buffer,
so no tensor is ever held whole in RAM and nothing touches VRAM.

The PLE table is the `per_layer_token_embd.weight` tensor, 28.8 GB of IQ4_NL in shard 1 of the IQ2_XS
Dongfangshuo package (measured from that file's header). The engine reads it through --ple-gguf and, under
--no-ple, skips layer 1's PLE entirely (src/program/generate.cpp), so a copy without the table runs with
--no-ple. Everything else is copied as-is: the six small `blk.1.ple_*` projections and the `qwen4exp.ple.*`
metadata stay (the known-good noPLE files keep them; --no-ple never reads them), and only the `split.*`
metadata entries are dropped, because the output is one file.

    python tools/strip_ple.py IN.gguf                  # out beside IN, same name + -noPLE
    python tools/strip_ple.py IN-00001-of-00002.gguf   # every shard of the split merged into one -noPLE file
    python tools/strip_ple.py IN.gguf OUT.gguf         # explicit output path
    python tools/strip_ple.py IN.gguf --dry-run        # the plan only: shards, dropped tensors, sizes
    python tools/strip_ple.py IN.gguf --verify         # + a SHA-256 of every kept tensor, input and output

Any shard of a split can be given; the siblings come from the -NNNNN-of-NNNNN name, so a package is named once
and the tool does the whole set. The metadata section is copied byte for byte (kv_spans in tools/gguf_reader.py),
never re-serialized. The copy is checked on the way: every tensor's byte count comes from the block geometry,
each tensor must fit its shard's file size, the output's size is checked at the end, and the output header is
re-parsed before the tool reports success.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _paths import gguf_lib  # noqa: E402
import gguf_reader  # noqa: E402

GGUF = gguf_lib()  # noqa: E402  (tools/strata_gguf.py; STRATA_GGUF_PY selects llama.cpp's gguf-py instead)

GGUF_MAGIC = gguf_reader.GGUF_MAGIC
GGUF_VERSION = 3                                # the only version gguf_reader parses

SPLIT_RE = re.compile(r"^(?P<stem>.+)-(?P<no>\d{5})-of-(?P<count>\d{5})\.gguf$")
#: the PLE table, by the name the engine's loader looks up (src/kernels/ngram.cpp, src/program/generate.cpp)
PLE_TABLE = "per_layer_token_embd.weight"
#: the layer-1 projections; only dropped on --drop-ple-weights
PLE_WEIGHTS_RE = re.compile(r"blk\.\d+\.ple_")


def fail(msg: str) -> None:
    sys.exit(f"strip_ple: {msg}")


def gb(n: int) -> str:
    return f"{n / 1e9:.2f} GB"


# ------------------------------------------------------------------ the package
def find_shards(inp: Path) -> list[Path]:
    """The named file, or every shard of the -NNNNN-of-NNNNN split it belongs to, in shard order."""
    m = SPLIT_RE.match(inp.name)
    if m is None:
        if not inp.is_file():
            fail(f"{inp}: no such file")
        return [inp]
    count = int(m.group("count"))
    shards = [inp.with_name(f"{m.group('stem')}-{i:05d}-of-{count:05d}.gguf") for i in range(1, count + 1)]
    missing = [s.name for s in shards if not s.is_file()]
    if missing:
        fail(f"shard(s) of the {count}-shard split not found: {', '.join(missing)}")
    return shards


def tensor_bytes(t: gguf_reader.TensorInfo) -> int:
    """The size the block geometry says this tensor must have; a wrong one would silently desync the copy."""
    entry = GGUF.GGML_QUANT_SIZES.get(t.type_id)   # IntEnum keys, an int index works
    if entry is None:
        fail(f"{t.name}: unknown ggml type {t.type_id} (no block geometry for it)")
    block_elems, block_bytes = entry
    if t.elements % block_elems:
        fail(f"{t.name}: {t.elements:,} elements is not a multiple of the {block_elems}-element block")
    return t.elements // block_elems * block_bytes


def parse_shard(shard: Path) -> gguf_reader.GGUFFile:
    try:
        return gguf_reader.GGUFFile(shard)
    except ValueError as e:
        fail(f"{shard} ({shard.stat().st_size:,} bytes) does not parse as a GGUF v3 header, it may be an "
             f"incomplete download: {e}")


def default_output(inp: Path) -> Path:
    m = SPLIT_RE.match(inp.name)
    stem = m.group("stem") if m else inp.stem
    return inp.with_name(f"{stem}-noPLE.gguf")


# ------------------------------------------------------------------ the plan
@dataclass
class TensorJob:
    shard: Path
    info: gguf_reader.TensorInfo
    n_bytes: int
    in_offset: int            # absolute file offset of the tensor's data in its shard
    out_offset: int = 0       # offset of the tensor's data inside the output's data section (aligned)


@dataclass
class Plan:
    shards: list[Path]
    jobs: list[TensorJob]
    dropped_tensors: list[str]
    dropped_kv: list[str]
    kv_spans: dict[str, tuple[int, int]]      # shard 1's metadata entries to copy, byte ranges in it
    head: gguf_reader.GGUFFile
    total_tensors: int
    out_size: int


def drop_because(name: str, args: argparse.Namespace) -> bool:
    if name == PLE_TABLE:
        return True
    if args.drop_ple_weights and PLE_WEIGHTS_RE.match(name):
        return True
    return any(re.search(rx, name) for rx in args.extra_drop)


def plan_package(args: argparse.Namespace) -> Plan:
    shards = find_shards(args.input)
    head = parse_shard(shards[0])
    kv_spans = {k: v for k, v in head.kv_spans.items() if not k.startswith("split.")}
    dropped_kv = sorted(k for k in head.kv_spans if k.startswith("split."))

    jobs: list[TensorJob] = []
    dropped_tensors: list[str] = []
    total_tensors = 0
    for shard in shards:
        f = head if shard is shards[0] else parse_shard(shard)
        total_tensors += len(f.tensors)
        prev_off = -1
        for t in f.tensors:
            if prev_off >= 0 and t.offset <= prev_off:
                fail(f"{shard.name}: tensor {t.name} offset {t.offset:,} does not advance (prev {prev_off:,})")
            prev_off = t.offset
            n = tensor_bytes(t)
            if f.data_start + t.offset + n > shard.stat().st_size:
                fail(f"{shard.name}: tensor {t.name} ends past the file's {shard.stat().st_size:,} bytes")
            if drop_because(t.name, args):
                dropped_tensors.append(f"{t.name}  {t.type_name}  {tuple(t.shape)}  {gb(n)}  [{shard.name}]")
                continue
            jobs.append(TensorJob(shard, t, n, f.data_start + t.offset))

    if not dropped_tensors:
        fail(f"{PLE_TABLE} is not in {shards[0].name}: nothing to strip (is this file already noPLE?)")
    # the output's data section: every tensor aligned to the file's alignment, the offsets the header declares
    off = 0
    for j in jobs:
        off = (off + head.alignment - 1) // head.alignment * head.alignment
        j.out_offset = off
        off += j.n_bytes
    out_size = len(header_bytes(head, kv_spans, jobs, head.alignment)) + off
    return Plan(shards, jobs, dropped_tensors, dropped_kv, kv_spans, head, total_tensors, out_size)


def header_bytes(head: gguf_reader.GGUFFile, kv_spans: dict[str, tuple[int, int]],
                 jobs: list[TensorJob], alignment: int) -> bytes:
    """The output's whole header section: magic, counts, shard 1's KV bytes (minus split.*), tensor infos,
    padded to the alignment."""
    out = bytearray(struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, len(jobs), len(kv_spans)))
    with head.path.open("rb") as fh:
        for start, end in kv_spans.values():
            fh.seek(start)
            out += fh.read(end - start)
    for j in jobs:
        name = j.info.name.encode("utf-8")
        shape = j.info.shape
        out += struct.pack("<Q", len(name)) + name
        out += struct.pack("<I", len(shape))
        out += struct.pack(f"<{len(shape)}Q", *shape)
        out += struct.pack("<IQ", j.info.type_id, j.out_offset)   # set by plan_package
    return bytes(out) + b"\x00" * ((-len(out)) % alignment)


# ------------------------------------------------------------------ the copy
def copy(args: argparse.Namespace, p: Plan, out: Path) -> None:
    header = header_bytes(p.head, p.kv_spans, p.jobs, p.head.alignment)
    chunk = args.chunk_mb * 1024 * 1024
    in_hashes = [hashlib.sha256() for _ in p.jobs] if args.verify else None
    shard_of = {s: i + 1 for i, s in enumerate(p.shards)}

    t0 = time.time()
    done = 0
    pos = len(header)                     # the file offset the next write lands at
    with out.open("wb", buffering=0) as fout:
        fout.write(header)
        for shard in p.shards:
            with shard.open("rb", buffering=0) as fin:
                shard_jobs = [(k, j) for k, j in enumerate(p.jobs) if j.shard is shard]
                if not shard_jobs:
                    continue
                print(f"[{shard_of[shard]}/{len(p.shards)}] {shard.name}: {len(shard_jobs)} tensors", flush=True)
                for k, j in shard_jobs:
                    want = len(header) + j.out_offset
                    if pos != want:                       # the alignment gap the header promised
                        fout.write(b"\x00" * (want - pos))
                        pos = want
                    fin.seek(j.in_offset)
                    left = j.n_bytes
                    while left:
                        buf = fin.read(min(chunk, left))
                        if not buf:
                            fail(f"{shard.name}: ended {left:,} bytes into tensor {j.info.name}")
                        fout.write(buf)
                        if in_hashes is not None:
                            in_hashes[k].update(buf)
                        left -= len(buf)
                    pos += j.n_bytes
                    done += j.n_bytes
                    if j.n_bytes >= 1 << 20 or k == shard_jobs[-1][0]:
                        dt = time.time() - t0
                        rate = done / dt / 1e9 if dt > 0 else 0.0
                        print(f"  {j.info.name}  {j.info.type_name}  {gb(j.n_bytes)}  "
                              f"({gb(done)} done, {rate:.2f} GB/s)", flush=True)
        fout.flush()
        os.fsync(fout.fileno())
    dt = time.time() - t0
    print(f"copied {gb(done)} of tensor data in {dt:.0f}s ({done / dt / 1e9:.2f} GB/s) -> {out}", flush=True)

    if in_hashes is not None:
        verify(out, p, in_hashes)


def verify(out: Path, p: Plan, in_hashes: list[hashlib.sha256]) -> None:
    """Re-read every kept tensor from the output and compare against the input-side hash from the copy."""
    f = gguf_reader.GGUFFile(out)
    by_name = {t.name: (t, t.expected_bytes()) for t in f.tensors}
    for j, want in zip(p.jobs, in_hashes):
        entry = by_name.get(j.info.name)
        if entry is None:
            fail(f"verify: {j.info.name} is missing from the output")
        t, n = entry
        got = hashlib.sha256()
        with out.open("rb", buffering=0) as fh:
            fh.seek(f.data_start + t.offset)
            left = n if n is not None else j.n_bytes
            while left:
                buf = fh.read(min(1 << 20, left))
                got.update(buf)
                left -= len(buf)
        if got.digest() != want.digest():
            fail(f"verify: {j.info.name} differs between input and output")
    print(f"verified: {len(p.jobs)} tensors, SHA-256 identical on both sides", flush=True)


def check_result(out: Path, p: Plan) -> None:
    """Re-parse the finished file: size, tensor list, metadata keys, per-tensor byte counts."""
    real = out.stat().st_size
    if real != p.out_size:
        fail(f"{out}: is {real:,} bytes, the plan said {p.out_size:,}")
    f = gguf_reader.GGUFFile(out)
    if set(f.metadata) != set(p.kv_spans):
        fail(f"{out}: metadata keys changed: {set(f.metadata) ^ set(p.kv_spans)}")
    if [t.name for t in f.tensors] != [j.info.name for j in p.jobs]:
        fail(f"{out}: the tensor list does not match the plan")
    for t in f.tensors:
        n = t.expected_bytes()
        if n is not None and n != tensor_bytes(t):
            fail(f"{out}: {t.name}: byte count disagrees between the two geometry tables")


# ------------------------------------------------------------------ the cli
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Copy a GGUF package (a file or a -NNNNN-of-NNNNN split) into one file without the PLE "
                    "n-gram table, streaming; run the result with the engine's --no-ple.")
    p.add_argument("input", type=Path, help="any shard of the package, or a single-file GGUF")
    p.add_argument("output", nargs="?", type=Path, default=None,
                   help="output path (default: beside the input, same name + -noPLE)")
    p.add_argument("--drop-ple-weights", action="store_true",
                   help="also drop the blk.N.ple_* projection tensors (~66 MB; --no-ple never reads them)")
    p.add_argument("--extra-drop", action="append", default=[], metavar="REGEX",
                   help="additionally drop tensors whose name matches this regex (repeatable)")
    p.add_argument("--chunk-mb", type=int, default=16, help="copy buffer size in MB (default 16)")
    p.add_argument("--dry-run", action="store_true", help="print the plan and exit; write nothing")
    p.add_argument("--verify", action="store_true",
                   help="after the copy, re-read the output and SHA-256 every kept tensor (slower)")
    p.add_argument("--force", action="store_true", help="overwrite an existing output file")
    args = p.parse_args(argv)
    if args.chunk_mb < 1:
        fail("--chunk-mb must be at least 1")
    out = args.output if args.output is not None else default_output(args.input)
    if out.exists() and not args.force:
        fail(f"{out} already exists (use --force to overwrite)")

    plan = plan_package(args)
    if any(out == s or out.resolve() == s.resolve() for s in plan.shards):
        fail(f"{out}: the output must not be one of the input shards")
    print(f"plan: {len(plan.shards)} shard(s), {plan.total_tensors} tensors, alignment {plan.head.alignment}")
    for d in plan.dropped_tensors:
        print(f"drop  {d}")
    print(f"keep  {len(plan.jobs)} tensors, {gb(sum(j.n_bytes for j in plan.jobs))} of tensor data")
    print(f"kv    keep {len(plan.kv_spans)} entries copied byte for byte; "
          f"drop {', '.join(plan.dropped_kv) or 'nothing'}")
    out.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out.parent).free
    print(f"out   {out}  {gb(plan.out_size)}  (free space here: {gb(free)})")
    if free < plan.out_size:
        fail(f"{out.parent} has {gb(free)} free, the output needs {gb(plan.out_size)}")
    if args.dry_run:
        print("dry run: nothing written")
        return 0

    # The copy lands on a .tmp beside the output and moves into place only once it is checked: an interrupted
    # copy (a full disk, Ctrl-C) would otherwise leave a corrupt file that looks complete.
    tmp = out.with_name(out.name + ".tmp")
    try:
        copy(args, plan, tmp)
        check_result(tmp, plan)
    except BaseException:                       # fail() exits with SystemExit; a Ctrl-C lands here too
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, out)
    print(f"done: {out} ({gb(plan.out_size)}, {len(plan.jobs)} tensors); run the engine with --no-ple "
          f"(the PLE table is not in this file)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
