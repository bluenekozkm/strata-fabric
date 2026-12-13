"""tools/sfarbic.py - the one-file model format (sfarbic v1): a single model.sfarbic that is everything the
engine needs at runtime - no GGUF beside it, the experts stored once.

    python tools/sfarbic.py to-sfarbic --gguf <model>-00001-of-00002.gguf [--out model.sfarbic] [--compat-bf16]
    python tools/sfarbic.py to-gguf model.sfarbic --out DIR      (rebuilds a GGUF iq_pack.py can repack)
    python tools/sfarbic.py inspect model.sfarbic

The format (PLAN .omc/sfarbic/PLAN.md, v1): a 4096-byte header, then six sections in tag order, every section
starting at a 4096-aligned offset so the engine can mmap each one straight from the file:

    header   magic "SFARBIC\0" (8 B), u32 version=1, u32 flags (bit0: has_hadamard), u32 n_sections,
             u32 pad, then the section table at offset 24: 24 B per entry {u32 tag, u32 reserved, u64 offset,
             u64 size} (PLAN's field list; its "16 B each" note is the arithmetic slip - the four fields are
             24 bytes), zero-padded to offset 4024; u64 file_size at 4024; a 64-byte hex fingerprint at 4032
             (sha256 of the native_experts.txt text + every shard's name and size - the reuse check
             experts.bin.src.json does, in the header).
    TAG_NATIVE  (0x1) a complete self-contained GGUF v3: the source KV (split.* removed, plus the sfarbic.* keys
             below), the tensor directory and the raw block bytes of every tensor the engine serves natively
             (the index rows marked native, token_embd/output when quantized, the NVFP4 .scale tensors).
             NO experts, NO PLE, NO MTP block.  Three sfarbic keys live in this GGUF's metadata:
             `sfarbic.tensor_order` (string array: the source's tensor names in file order, fused tensors kept
             under their fused name, experts folded to one trio per layer, MTP block and PLE out - to-gguf
             writes the rebuilt GGUF in this order), `sfarbic.experts` (JSON: n_expert and every layer's expert
             types and shapes, so to-gguf can re-encode the arena as GGUF tensors) and `sfarbic.conversions`
             (the conversions.json record, schema 1).
    TAG_INDEX   (0x2) index.txt text, byte-compatible with the pack's index (v3 rows).
    TAG_DENSE   (0x3) the dense.bin arena: index kind 2/3/4/5 tensors, 64-aligned, same order.
    TAG_EXPERTS (0x4) the experts.bin arena: layer-major contiguous [gate|up|down|NVFP4-tail] blobs x n_expert,
             byte-identical to experts.bin.
    TAG_TABLE   (0x5) native_experts.txt text; when flags.has_hadamard, a u64 length and the hadamard.txt text
             follow.  The pack's completion marker, embedded.
    TAG_TOKEN   (0x6) the tokenizer files as length-prefixed blobs: u32 name_len, name, u64 size, bytes,
             repeated (sorted by name).

sfarbic is ALWAYS noPLE (per_layer_token_embd.weight is not in the file) and carries NO MTP drafter data (the
trunk only, like iq_pack).

to-sfarbic reuses tools/iq_pack.py's pipeline (expert_layout, build_standalone's rows, convert/FORM/FUSED,
layer_blobs) and streams from the source shards with memmaps - one layer's blobs at a time.  The file is written
under a .part name and renamed when complete.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import struct
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gguf_reader as G  # noqa: E402
import iq_pack as IP  # noqa: E402

MAGIC = b"SFARBIC\0"          # 8 bytes: "SFARBIC" + one NUL, as the header's magic field
VERSION = 1
FLAG_HADAMARD = 1
TAG_NATIVE, TAG_INDEX, TAG_DENSE, TAG_EXPERTS, TAG_TABLE, TAG_TOKEN = 1, 2, 3, 4, 5, 6
TAG_NAMES = {TAG_NATIVE: "NATIVE", TAG_INDEX: "INDEX", TAG_DENSE: "DENSE", TAG_EXPERTS: "EXPERTS",
             TAG_TABLE: "TABLE", TAG_TOKEN: "TOKEN"}
HEADER_SIZE = 4096
SECTION_ALIGN = 4096
_TABLE_OFF = 24          # the section table starts here, 24 B per entry, zero-padded to _FILE_SIZE_OFF
_FILE_SIZE_OFF = 4024
_FP_OFF = 4032           # 64 B: the hex fingerprint
_GGUF_ALIGN = 32         # the native GGUF's tensor alignment (general.alignment unset: 32, as GGUFFile assumes)


# ------------------------------------------------------------------ header
def read_header(path) -> dict:
    """The sfarbic header: version, flags, section entries [(tag, offset, size)], file_size, fingerprint."""
    with open(path, "rb") as f:
        head = f.read(HEADER_SIZE)
    if len(head) < HEADER_SIZE or head[:8] != MAGIC:
        raise ValueError("%s is not a sfarbic file (bad magic)" % path)
    version, flags, n_sections = struct.unpack_from("<III", head, 8)
    if version != VERSION:
        raise ValueError("%s: sfarbic v%d, this tool reads v%d" % (path, version, VERSION))
    entries = []
    for i in range(n_sections):
        tag, _reserved, off, size = struct.unpack_from("<IIQQ", head, _TABLE_OFF + 24 * i)
        entries.append((tag, off, size))
    (file_size,) = struct.unpack_from("<Q", head, _FILE_SIZE_OFF)
    fingerprint = head[_FP_OFF:_FP_OFF + 64].decode("ascii")
    return {"version": version, "flags": flags, "entries": entries, "file_size": file_size,
            "fingerprint": fingerprint}


def section_bytes(path, hdr: dict, tag: int) -> bytes:
    for t, off, size in hdr["entries"]:
        if t == tag:
            with open(path, "rb") as f:
                f.seek(off)
                return f.read(size)
    raise KeyError("sfarbic has no TAG_%s section" % TAG_NAMES.get(tag, tag))


def source_fingerprint(table_text: str, model: IP.Model) -> str:
    """The header fingerprint: sha256 of the native_experts.txt text + every shard's name and size (the reuse
    check experts.bin.src.json does, over the same inputs)."""
    h = hashlib.sha256()
    h.update(table_text.encode("utf-8"))
    for p, s in zip(model.paths, model.sizes):
        h.update(("%s:%d\n" % (p.name, s)).encode("utf-8"))
    return h.hexdigest()


# ------------------------------------------------------------------ the native GGUF section
def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _gguf_kv_str(key: str, val: str) -> bytes:
    return _gguf_str(key) + struct.pack("<I", 8) + _gguf_str(val)


def _gguf_kv_uint(key: str, val: int) -> bytes:
    """A GGUF uint32 metadata key (value type 4) - used to rewrite block_count / nextn_predict_layers."""
    return _gguf_str(key) + struct.pack("<II", 4, val & 0xFFFFFFFF)


def _gguf_kv_str_array(key: str, vals: list) -> bytes:
    out = _gguf_str(key) + struct.pack("<II", 9, 8) + struct.pack("<Q", len(vals))
    return out + b"".join(_gguf_str(v) for v in vals)


def _gguf_kv_trunc_array(key: str, vals: list) -> bytes:
    """A per-block GGUF array cut to the trunk's layers: ints as u32 elements, bools as 1-byte flags.  The
    source file lists one entry per BLOCK (trunk + the in-file MTP drafter); the native header reports the
    trunk, so the engine's per-block checks (compress_ratios, recurrent_layers) see a matching length."""
    if vals and all(isinstance(v, bool) for v in vals):
        return _gguf_str(key) + struct.pack("<II", 9, 7) + struct.pack("<Q", len(vals)) \
            + bytes(1 if v else 0 for v in vals)
    return _gguf_str(key) + struct.pack("<II", 9, 4) + struct.pack("<Q", len(vals)) \
        + struct.pack("<%dI" % len(vals), *[v & 0xFFFFFFFF for v in vals])


def _tensor_order(model: IP.Model, geo: dict) -> list:
    """The source's tensor names in file order, as the rebuilt GGUF lists them: the MTP block and the PLE table
    out, each expert trio written once (gate, up, down at the position of the layer's first expert tensor),
    fused tensors kept under their fused name (to-gguf expands them)."""
    order, seen = [], set()
    for name in model.where:
        l = IP.blk_layer(name)
        if l >= geo["layers"] or name in IP.NOT_IN_PACK:
            continue
        if IP.is_expert(name):
            key = "blk.%d" % l                           # the trio is emitted once, at the layer's first expert
            if key in seen:
                continue
            seen.add(key)
            for r in IP.ROLES:
                n = "blk.%d.ffn_%s_exps.weight" % (l, r)
                if n in model.where:
                    order.append(n)
            continue
        order.append(name)
    return order


def _native_source(model: IP.Model, name: str, geo: dict):
    """(where entry, first row) of a native index row: the tensor itself, or the fused tensor it was split
    from with the part's first row (the part's bytes are that tensor's rows)."""
    if name in model.where:
        return model.where[name], 0
    suffix = re.sub(r"^blk\.\d+\.", "", name)
    prefix = name[:len(name) - len(suffix)]
    for fname, w in model.where.items():
        fsuffix = re.sub(r"^blk\.\d+\.", "", fname)
        fused = IP.fused_rows(fsuffix, geo)
        if fused is None:
            continue
        fprefix = fname[:len(fname) - len(fsuffix)]
        for part, row0, _rows in fused:
            if fprefix + part == name:
                return w, row0
    raise KeyError(name)


def _native_gguf_head(model: IP.Model, native_rows: list, geo: dict, tensor_order: list, experts_meta: dict,
                      records: list, compat_bf16: bool) -> bytes:
    """TAG_NATIVE's GGUF header: magic/version/counts, the source KV verbatim (split.* and any stale sfarbic.*
    out) + the sfarbic.* keys, then the tensor directory of the native tensors.  Payloads follow, streamed.
    A fused tensor's native part is listed under its split name with the rows it owns."""
    g = model.files[0]
    mm = np.memmap(g.path, dtype=np.uint8, mode="r")
    kv = bytearray()
    n_kv = 0
    for key in g.metadata:
        if key.startswith("split.") or key.startswith("sfarbic."):
            continue
        # The in-file MTP drafter (nextn_predict_layers) stays out of this pack - the engine's --mtp runs it from a
        # separate pack - so the native header reports the trunk: block_count is the layer count the expert table
        # actually has, and nextn_predict_layers is 0.  Without this the engine reads the source block_count and
        # expects expert rows for the dropped MTP layers ("layer N is missing or not contiguous").  A model with no
        # in-file MTP has geo["nextn"] == 0 and is copied verbatim.
        if geo["nextn"] and key.endswith(".block_count"):
            kv += _gguf_kv_uint(key, geo["layers"])
        elif geo["nextn"] and key.endswith(".nextn_predict_layers"):
            kv += _gguf_kv_uint(key, 0)
        elif geo["nextn"] and isinstance(g.metadata.get(key), list) and len(g.metadata[key]) == geo["blocks"]:
            # a per-BLOCK array (compress_ratios, recurrent_layers, ...): the source lists trunk + drafter,
            # the native header reports the trunk only, so cut it to the trunk's layers
            kv += _gguf_kv_trunc_array(key, g.metadata[key][:geo["layers"]])
        else:
            a, b = g.kv_spans[key]
            kv.extend(mm[a:b])
        n_kv += 1
    kv += _gguf_kv_str_array("sfarbic.tensor_order", tensor_order)
    kv += _gguf_kv_str("sfarbic.experts", json.dumps(experts_meta, separators=(",", ":")))
    kv += _gguf_kv_str("sfarbic.conversions", json.dumps({
        "schema": 1, "tool": "tools/sfarbic.py", "compat_bf16": compat_bf16,
        "tensors": records}, separators=(",", ":")))
    n_kv += 3
    ti = bytearray()
    off = 0
    for r in native_rows:
        name, ne0, ne1 = r[0], int(r[7]), int(r[8])
        (w, row0), t = _native_source(model, name, geo), None
        t = w[1]
        dims = [ne0] if ne1 == 0 else [ne0, ne1]
        ti += _gguf_str(name) + struct.pack("<I", len(dims)) + struct.pack("<%dQ" % len(dims), *dims)
        ti += struct.pack("<IQ", t.type_id, off)
        size = ne0 * ne1 // G.BLOCK_GEOMETRY[t.type_name][0] * G.BLOCK_GEOMETRY[t.type_name][1] \
            if ne1 else t.expected_bytes()
        off += (size + _GGUF_ALIGN - 1) // _GGUF_ALIGN * _GGUF_ALIGN
    head = struct.pack("<IIQQ", G.GGUF_MAGIC, 3, len(native_rows), n_kv) + bytes(kv) + bytes(ti)
    head += b"\0" * ((-len(head)) % _GGUF_ALIGN)
    return head


# ------------------------------------------------------------------ gguf -> sfarbic
def _tokenizer_files(src: pathlib.Path) -> dict:
    """The tokenizer export (tools/strata_tokenizer.extract) as {file name: bytes}, from a pack-time temp dir."""
    import strata_tokenizer
    with tempfile.TemporaryDirectory() as td:
        strata_tokenizer.extract(src, td)
        tdir = pathlib.Path(td) / "tokenizer"
        return {p.name: p.read_bytes() for p in sorted(tdir.iterdir()) if p.is_file()}


def to_sfarbic(gguf, out, compat_bf16: bool = False, experts: bool = True) -> int:
    """The whole model as one file.  `experts` is accepted for the CLI's sake: the arena is always in the file
    (one file is the point).  Streams the source shards by memmap; one layer's expert blobs at a time."""
    src = pathlib.Path(gguf).absolute()
    out = pathlib.Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model = IP.Model(src)
    g = model.files[0]
    geo = IP.trunk_geometry(g.metadata)
    if geo["layers"] <= 0:
        print("the model's metadata has no usable block_count / nextn_predict_layers")
        return 1
    got = IP.expert_layout(model, src, geo["layers"])
    if isinstance(got, str):
        print(got)
        return 1
    layout, table_text, n_expert, total = got
    t0 = layout[0][5]
    had = IP.hadamard_spec(g.metadata, layout, int(t0[0].shape[0]), int(t0[2].shape[0]))
    if isinstance(had, str) and not had.startswith("# strata hadamard"):
        print("prism.hadamard: " + had)
        return 1
    if had is not None:
        table_text = IP.native_experts_v5(table_text)
        if not table_text.startswith("# strata native experts v5:"):
            print("prism.hadamard: " + table_text)
            return 1
    rows, dense, records, converted, served = IP.build_standalone(model, geo, compat_bf16)
    index, _pool = IP.index_text(rows, src, served)
    token_files = _tokenizer_files(src)
    tensor_order = _tensor_order(model, geo)
    experts_meta = {"n_expert": n_expert, "layers": [
        {"l": l, "gu": ts[0].type_id, "d": ts[2].type_id,
         "gshape": list(ts[0].shape), "dshape": list(ts[2].shape)}
        for l, _gt, _dt, _off, _blob, ts in layout]}
    native_rows = [r for r in rows if r[9] == "8"]
    fingerprint = source_fingerprint(table_text, model)

    part = out.with_name(out.name + ".part")
    secs = {}
    with open(part, "wb") as fo:
        fo.write(b"\0" * HEADER_SIZE)                       # header, filled in at the end

        def pad_to_4096():
            pos = fo.tell()
            if pos % SECTION_ALIGN:
                fo.write(b"\0" * (SECTION_ALIGN - pos % SECTION_ALIGN))

        def write_sec(tag, data):
            pad_to_4096()
            start = fo.tell()
            fo.write(data)
            secs[tag] = (start, len(data))

        # ---- TAG_NATIVE: the GGUF header, then the native payloads straight from the shards
        pad_to_4096()
        start = fo.tell()
        head = _native_gguf_head(model, native_rows, geo, tensor_order, experts_meta, records, compat_bf16)
        fo.write(head)
        for r in native_rows:
            name, ne0, ne1 = r[0], int(r[7]), int(r[8])
            (w, row0), = (_native_source(model, name, geo),)
            _g, t, mm, _p = w
            raw = IP.tensor_bytes(mm, _g, t)
            if ne1:
                geom = G.BLOCK_GEOMETRY[t.type_name]
                row_bytes = ne0 // geom[0] * geom[1]
                raw = raw[row0 * row_bytes:(row0 + ne1) * row_bytes]
            fo.write(raw)
            fo.write(b"\0" * ((-raw.size) % _GGUF_ALIGN))
        secs[TAG_NATIVE] = (start, fo.tell() - start)
        # ---- INDEX, DENSE, EXPERTS, TABLE, TOKEN
        write_sec(TAG_INDEX, index.encode("utf-8"))
        write_sec(TAG_DENSE, dense)
        pad_to_4096()
        start = fo.tell()
        for l, _gt, _dt, _off, blob, ts in layout:
            chunk = IP.layer_blobs(model, n_expert, l, blob, ts)
            if chunk is None:
                return 1
            fo.write(chunk.tobytes())
            if l % 8 == 0:
                print("  layer %2d  %-8s/%-7s blob %8d" % (l, ts[0].type_name, ts[2].type_name, blob), flush=True)
        secs[TAG_EXPERTS] = (start, fo.tell() - start)
        table = table_text.encode("utf-8")
        if had is not None:
            hb = had.encode("utf-8")
            table += struct.pack("<Q", len(hb)) + hb
        write_sec(TAG_TABLE, table)
        tokens = bytearray()
        for name, data in sorted(token_files.items()):
            nb = name.encode("utf-8")
            tokens += struct.pack("<I", len(nb)) + nb + struct.pack("<Q", len(data)) + data
        write_sec(TAG_TOKEN, bytes(tokens))
        file_size = fo.tell()
        # ---- the header
        fo.seek(0)
        fo.write(MAGIC)
        fo.write(struct.pack("<III", VERSION, FLAG_HADAMARD if had is not None else 0, len(secs)))
        fo.write(struct.pack("<I", 0))                      # pad
        table = bytearray(_FILE_SIZE_OFF - _TABLE_OFF)
        for i, tag in enumerate((TAG_NATIVE, TAG_INDEX, TAG_DENSE, TAG_EXPERTS, TAG_TABLE, TAG_TOKEN)):
            off, size = secs[tag]
            table[24 * i:24 * i + 24] = struct.pack("<IIQQ", tag, 0, off, size)
        fo.write(bytes(table))
        fo.write(struct.pack("<Q", file_size))
        fp = fingerprint.encode("ascii")
        assert len(fp) == 64
        fo.write(fp)
        fo.truncate(file_size)
    os.replace(part, out)
    print("sfarbic: %s (%.2f GiB): %d native tensors, %d index rows, %.2f GiB experts, fingerprint %s"
          % (out, file_size / 2**30, len(native_rows), len(rows), total / 2**30, fingerprint[:16]))
    return 0


# ------------------------------------------------------------------ sfarbic -> gguf
def to_gguf(sfarbic, out_dir) -> int:
    """Rebuild a GGUF (one shard) from a sfarbic: TAG_NATIVE's KV and tensors verbatim, the dense rows as
    tensors in their stored type (index kinds 4/5/2/3 -> BF16/F16/F32/F32), the expert arena re-encoded as
    blk.N.ffn_{gate,up,down}_exps tensors with the table's types (NVFP4 tails -> .scale tensors).  The result
    is repackable by tools/iq_pack.py and loadable by the engine's --native path."""
    path = pathlib.Path(sfarbic)
    hdr = read_header(path)
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / (path.stem + ".gguf")
    native_b = section_bytes(path, hdr, TAG_NATIVE)
    index_t = section_bytes(path, hdr, TAG_INDEX).decode("utf-8")
    table_b = section_bytes(path, hdr, TAG_TABLE)
    if hdr["flags"] & FLAG_HADAMARD:
        (had_len,) = struct.unpack_from("<Q", table_b, len(table_b) - 8)
        table_text = table_b[:len(table_b) - 8 - had_len].decode("utf-8")
    else:
        table_text = table_b.decode("utf-8")
    with tempfile.TemporaryDirectory() as td:
        npath = pathlib.Path(td) / "native.gguf"
        npath.write_bytes(native_b)
        g = G.GGUFFile(npath)
        nmm = np.memmap(npath, dtype=np.uint8, mode="r")
        tensor_order = g.metadata.get("sfarbic.tensor_order")
        if not tensor_order:
            raise ValueError("%s: TAG_NATIVE carries no sfarbic.tensor_order" % path)
        experts_meta = json.loads(g.metadata["sfarbic.experts"])
        n_expert = experts_meta["n_expert"]
        layer_meta = {m["l"]: m for m in experts_meta["layers"]}
        native = {t.name: t for t in g.tensors}
        geo = IP.trunk_geometry(g.metadata)
        # the rebuilt GGUF's KV: TAG_NATIVE's, verbatim (split.* is already out, the sfarbic.* keys ride)
        kv = bytearray()
        for key in g.metadata:
            a, b = g.kv_spans[key]
            kv += native_b[a:b]
        # index rows: the native names and the dense rows
        rows = [ln.split() for ln in index_t.splitlines() if ln and not ln.startswith("#")]
        native_names = {r[0] for r in rows if r[9] == "8"}
        dense = {r[0]: r for r in rows if r[9] != "8"}
        # the expert table: layer -> (gu, d, arena offset, blob).  The table's offset column names the layer's
        # first expert tensor in the SOURCE file; in the arena the layers are contiguous, so the arena offset is
        # the running sum of the blob sizes before this layer.
        experts = {}
        arena_at = 0
        for ln in table_text.splitlines():
            if not ln or ln.startswith("#"):
                continue
            f = ln.split()
            l, gu, d, _src_off, blob = int(f[0]), int(f[1]), int(f[2]), int(f[3]), int(f[4])
            experts[l] = (gu, d, arena_at, blob)
            arena_at += blob * n_expert
        am = np.memmap(path, dtype=np.uint8, mode="r")
        sec = {t: (o, s) for t, o, s in hdr["entries"]}
        dense_base = sec[TAG_DENSE][0]
        experts_base = sec[TAG_EXPERTS][0]

        def kind_type(kind: str) -> int:
            return {"4": 30, "5": 1, "2": 0, "3": 0}[kind]     # BF16, F16, F32, F32 (kind 3: the loader narrows)

        def role_bytes(type_id: int, shape: list) -> int:
            t = G.TensorInfo("x", shape, type_id, G.GGML_TYPES[type_id], 0)
            return t.expected_bytes()

        def native_item(name: str):
            t = native[name]
            size = t.expected_bytes()
            return (name, t.type_id, list(t.shape),
                    bytes(nmm[g.data_start + t.offset:g.data_start + t.offset + size]))

        def dense_item(name: str):
            r = dense[name]
            ne0, ne1 = int(r[7]), int(r[8])
            dims = [ne0] if ne1 == 0 else [ne0, ne1]
            a = dense_base + int(r[3])
            return (name, kind_type(r[2]), dims, bytes(am[a:a + int(r[4])]))

        def expert_item(name: str):
            l = IP.blk_layer(name)
            role = name.split(".")[2].split("_")[1]             # ffn_gate_exps -> gate
            gu, d, off, blob = experts[l]
            meta = layer_meta[l]
            # the blob is [gate | up | down | NVFP4 tail] per expert: gate and up share a type (expert_layout
            # checks), so up sits at per_gu and down after both
            per_gu = role_bytes(gu, meta["gshape"]) // n_expert
            per_d = role_bytes(d, meta["dshape"]) // n_expert
            if role == "down":
                type_id, per, role_off = d, per_d, 2 * per_gu
            elif role == "up":
                type_id, per, role_off = gu, per_gu, per_gu
            else:
                type_id, per, role_off = gu, per_gu, 0
            payload = bytearray()
            for e in range(n_expert):
                base = experts_base + off + e * blob + role_off
                payload.extend(am[base:base + per])
            return (name, type_id, list(shape := (meta["dshape"] if role == "down" else meta["gshape"])),
                    bytes(payload))

        def scale_items(l: int):
            """The NVFP4 tails of a layer as .scale tensors (one F32 per expert, the way nvfp4_convert writes
            them): the tail {s_gate, s_up, s_down, 0} sits after the three projections of every expert."""
            gu, d, off, blob = experts[l]
            meta = layer_meta[l]
            per_g = role_bytes(gu, meta["gshape"]) // n_expert
            per_u = per_g                                     # gate and up share a type (expert_layout checks)
            per_d = role_bytes(d, meta["dshape"]) // n_expert
            out = []
            for role_i, (role, type_id) in enumerate((("gate", gu), ("up", gu), ("down", d))):
                if type_id != 40:                             # GGML NVFP4
                    continue
                vals = np.empty(n_expert, dtype=np.float32)
                for e in range(n_expert):
                    (v,) = struct.unpack_from("<f", am, experts_base + off + e * blob + per_g + per_u + per_d
                                              + 4 * role_i)
                    vals[e] = v
                out.append(("blk.%d.ffn_%s_exps.scale" % (l, role), 0, [n_expert],
                            vals.astype("<f4").tobytes()))
            return out

        items = []
        emitted_scales = set()
        for name in tensor_order:
            suffix = re.sub(r"^blk\.\d+\.", "", name)
            fused = IP.fused_rows(suffix, geo)
            if fused is not None:
                prefix = name[:len(name) - len(suffix)]
                for part, _row0, _rows in fused:
                    n2 = prefix + part
                    if n2 in native:
                        items.append(native_item(n2))
                    else:
                        items.append(dense_item(n2))
                continue
            if name in native:
                items.append(native_item(name))
            elif name in dense:
                items.append(dense_item(name))
            elif IP.is_expert(name):
                items.append(expert_item(name))
            else:
                raise ValueError("%s: no source for tensor %s" % (path, name))
        # the NVFP4 .scale tensors ride with their layer's experts
        for l in experts:
            if any(tid == 40 for tid in (experts[l][0], experts[l][1])):
                for it in scale_items(l):
                    if it[0] not in {i[0] for i in items}:
                        items.append(it)
        # ---- write the GGUF: header, KV, tensor directory, payloads
        ti = bytearray()
        off = 0
        for name, type_id, dims, payload in items:
            ti += _gguf_str(name) + struct.pack("<I", len(dims)) + struct.pack("<%dQ" % len(dims), *dims)
            ti += struct.pack("<IQ", type_id, off)
            off += (len(payload) + _GGUF_ALIGN - 1) // _GGUF_ALIGN * _GGUF_ALIGN
        head = struct.pack("<IIQQ", G.GGUF_MAGIC, 3, len(items), len(g.metadata)) + bytes(kv) + bytes(ti)
        head += b"\0" * ((-len(head)) % _GGUF_ALIGN)
        part = dst.with_name(dst.name + ".part")
        with open(part, "wb") as fo:
            fo.write(head)
            for name, _type_id, _dims, payload in items:
                fo.write(payload)
                fo.write(b"\0" * ((-len(payload)) % _GGUF_ALIGN))
        os.replace(part, dst)
        print("gguf: %s (%d tensors, %.2f GiB)" % (dst, len(items), dst.stat().st_size / 2**30))
    return 0


# ------------------------------------------------------------------ inspect
def inspect(path) -> int:
    hdr = read_header(path)
    size = pathlib.Path(path).stat().st_size
    print("%s: sfarbic v%d, flags %d%s, %d sections, %d bytes (header says %d)"
          % (path, hdr["version"], hdr["flags"], " +hadamard" if hdr["flags"] & FLAG_HADAMARD else "",
             len(hdr["entries"]), size, hdr["file_size"]))
    for tag, off, sz in hdr["entries"]:
        print("  TAG_%-8s offset %12d  size %12d%s" % (TAG_NAMES.get(tag, tag), off, sz,
                                                       "" if off % SECTION_ALIGN == 0 else "  (MISALIGNED)"))
    print("  fingerprint %s" % hdr["fingerprint"])
    return 0 if size == hdr["file_size"] else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("to-sfarbic", help="pack a model's GGUF shards into one sfarbic file")
    p.add_argument("--gguf", required=True, help="the model's shard 1")
    p.add_argument("--out", default="model.sfarbic")
    p.add_argument("--experts", action="store_true", help="the experts arena (always written: one file is the point)")
    p.add_argument("--compat-bf16", action="store_true")
    p = sub.add_parser("to-gguf", help="rebuild a GGUF from a sfarbic (repackable by iq_pack.py)")
    p.add_argument("sfarbic")
    p.add_argument("--out", default=".")
    p = sub.add_parser("inspect", help="show the sections, sizes and fingerprint")
    p.add_argument("sfarbic")
    a = ap.parse_args(argv)
    if a.cmd == "to-sfarbic":
        return to_sfarbic(a.gguf, a.out, compat_bf16=a.compat_bf16)
    if a.cmd == "to-gguf":
        return to_gguf(a.sfarbic, a.out)
    return inspect(a.sfarbic)


if __name__ == "__main__":
    raise SystemExit(main())
