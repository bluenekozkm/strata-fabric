"""Tests for tools/strip_ple.py: the split merge, the PLE table drop, the split.* metadata drop, the output
naming, the refusal paths, and the KV byte spans in tools/gguf_reader.py that the byte-for-byte KV copy rides on.

    python -m unittest tools.test_strip_ple -v

The packages here are synthetic: raw GGUF v3 bytes written by the test's own encoder (an independent
implementation of the layout), two shards small enough to build in a temp dir, with a fake
`per_layer_token_embd.weight` in shard 1. Every kept tensor's bytes are compared against what was written,
so the test fails if the copy shifts by even one byte.
"""
from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import gguf_reader  # noqa: E402
import strip_ple as SP  # noqa: E402

F32, BF16 = 0, 30


# ------------------------------------------------------------------ an independent GGUF v3 writer
def wstr(x: str) -> bytes:
    b = x.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def kv_value(val) -> bytes:
    kind, v = val
    types = {"str": 8, "u32": 4, "u64": 10, "f32": 6, "bool": 7}
    if kind in types:
        fmt = {"str": None, "u32": "<I", "u64": "<Q", "f32": "<f", "bool": "<B"}[kind]
        if kind == "str":
            return struct.pack("<I", types[kind]) + wstr(v)
        return struct.pack("<I", types[kind]) + struct.pack(fmt, v)
    elem, items = v
    elem_id = {"str": 8, "u32": 4, "f32": 6}[elem]
    out = struct.pack("<IIQ", 9, elem_id, len(items))
    if elem == "str":
        out += b"".join(wstr(s) for s in items)
    else:
        fmt = {"u32": "<I", "f32": "<f"}[elem] * len(items)
        out += struct.pack(fmt, *items)
    return out


def build_gguf(path: Path, kvs: list[tuple[str, object]], tensors: list[tuple[str, tuple, int, bytes]],
               align: int = 32) -> dict[str, bytes]:
    """Write one GGUF v3 file; return {tensor name: payload bytes} for later comparison."""
    body = bytearray(struct.pack("<IIQQ", gguf_reader.GGUF_MAGIC, 3, len(tensors), len(kvs)))
    for key, val in kvs:
        body += wstr(key) + kv_value(val)
    payloads: dict[str, bytes] = {}
    infos = bytearray()
    data = bytearray()
    off = 0
    for name, shape, type_id, payload in tensors:
        payloads[name] = payload
        infos += wstr(name) + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *shape)
        infos += struct.pack("<IQ", type_id, off)
        data += payload
        data += b"\x00" * ((-len(data)) % align)
        off = len(data)
    body += infos
    body += b"\x00" * ((-len(body)) % align)
    path.write_bytes(bytes(body) + bytes(data))
    return payloads


def f32(*values: float) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def make_pkg(d: Path) -> tuple[Path, dict[str, bytes]]:
    """A two-shard package: shard 1 carries the metadata, the fake PLE table and three other tensors;
    shard 2 carries two tensors and only split.* metadata."""
    kvs1 = [
        ("general.architecture", ("str", "qwen4exp")),
        ("qwen4exp.block_count", ("u32", 48)),
        ("qwen4exp.ple.layers", ("arr_u32", ("u32", [1]))),
        ("general.sampling.temp", ("f32", 1.0)),
        ("general.tags", ("arr_str", ("str", ["qwen3_8", "moe"]))),
        ("split.no", ("u32", 0)),
        ("split.count", ("u32", 2)),
        ("split.tensors.count", ("u64", 7)),
    ]
    tensors1 = [
        ("output.weight", (4, 3), F32, f32(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)),
        ("token_embd.weight", (8,), F32, f32(0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 3.5, -3.5)),
        ("per_layer_token_embd.weight", (16, 2), F32, f32(*range(32))),
        ("blk.1.ple_key.weight", (4, 2), BF16, bytes(range(16))),
        ("blk.0.attn_norm.weight", (8,), F32, f32(*[0.1] * 8)),
    ]
    kvs2 = [
        ("split.no", ("u32", 1)),
        ("split.count", ("u32", 2)),
        ("split.tensors.count", ("u64", 7)),
        ("general.name", ("str", "second")),
    ]
    tensors2 = [
        ("blk.1.ffn_down_exps.weight", (8, 2), F32, f32(*[1.25] * 16)),
        ("blk.2.ffn_down_exps.weight", (8, 2), F32, f32(*[-1.25] * 16)),
    ]
    payloads = {}
    payloads.update(build_gguf(d / "Pkg-Test-Q4-00001-of-00002.gguf", kvs1, tensors1))
    payloads.update(build_gguf(d / "Pkg-Test-Q4-00002-of-00002.gguf", kvs2, tensors2))
    return d / "Pkg-Test-Q4-00001-of-00002.gguf", payloads


KEPT = ["output.weight", "token_embd.weight", "blk.1.ple_key.weight", "blk.0.attn_norm.weight",
        "blk.1.ffn_down_exps.weight", "blk.2.ffn_down_exps.weight"]


def tensor_bytes_of(f: gguf_reader.GGUFFile, name: str) -> bytes:
    t = next(t for t in f.tensors if t.name == name)
    with f.path.open("rb") as fh:
        fh.seek(f.data_start + t.offset)
        return fh.read(t.expected_bytes())


class StripPleTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def run_tool(self, *argv: str):
        rc = SP.main(list(argv))
        self.assertEqual(rc, 0)

    # ------------------------------------------------------------------ the happy path
    def test_merge_drops_table_and_split_kv(self):
        shard1, payloads = make_pkg(self.dir)
        self.run_tool(str(shard1))
        out = self.dir / "Pkg-Test-Q4-noPLE.gguf"
        self.assertTrue(out.is_file())
        f = gguf_reader.GGUFFile(out)
        self.assertEqual([t.name for t in f.tensors], KEPT)
        self.assertNotIn("per_layer_token_embd.weight", f.metadata)
        for key in ("split.no", "split.count", "split.tensors.count"):
            self.assertNotIn(key, f.metadata)
        self.assertEqual(f.metadata["general.architecture"], "qwen4exp")
        self.assertEqual(f.metadata["qwen4exp.block_count"], 48)
        self.assertEqual(f.metadata["qwen4exp.ple.layers"], [1])
        self.assertEqual(f.metadata["general.sampling.temp"], 1.0)
        self.assertEqual(f.metadata["general.tags"], ["qwen3_8", "moe"])
        for name in KEPT:
            self.assertEqual(tensor_bytes_of(f, name), payloads[name], name)

    def test_explicit_output_path(self):
        shard1, payloads = make_pkg(self.dir)
        out = self.dir / "elsewhere" / "renamed.gguf"
        self.run_tool(str(shard1), str(out))
        self.assertTrue(out.is_file())
        f = gguf_reader.GGUFFile(out)
        self.assertEqual([t.name for t in f.tensors], KEPT)
        self.assertEqual(tensor_bytes_of(f, "blk.2.ffn_down_exps.weight"), payloads["blk.2.ffn_down_exps.weight"])

    def test_any_shard_names_the_package(self):
        _shard1, _ = make_pkg(self.dir)
        shard2 = self.dir / "Pkg-Test-Q4-00002-of-00002.gguf"
        self.run_tool(str(shard2))
        out = self.dir / "Pkg-Test-Q4-noPLE.gguf"     # the name loses the shard suffix either way
        f = gguf_reader.GGUFFile(out)
        self.assertEqual([t.name for t in f.tensors], KEPT)

    def test_single_file_input(self):
        payloads = build_gguf(self.dir / "Solo-7B.gguf", [
            ("general.architecture", ("str", "qwen4exp")),
            ("per_layer_token_embd.weight", ("arr_u32", ("u32", [1]))),
        ], [
            ("token_embd.weight", (8,), F32, f32(*[0.25] * 8)),
            ("per_layer_token_embd.weight", (16, 2), F32, f32(*range(32))),
        ])
        self.run_tool(str(self.dir / "Solo-7B.gguf"))
        f = gguf_reader.GGUFFile(self.dir / "Solo-7B-noPLE.gguf")
        self.assertEqual([t.name for t in f.tensors], ["token_embd.weight"])
        self.assertEqual(tensor_bytes_of(f, "token_embd.weight"), payloads["token_embd.weight"])

    def test_drop_ple_weights_flag(self):
        make_pkg(self.dir)
        self.run_tool(str(self.dir / "Pkg-Test-Q4-00001-of-00002.gguf"), "--drop-ple-weights")
        f = gguf_reader.GGUFFile(self.dir / "Pkg-Test-Q4-noPLE.gguf")
        self.assertEqual([t.name for t in f.tensors], [n for n in KEPT if not n.startswith("blk.1.ple_")])

    def test_extra_drop_regex(self):
        make_pkg(self.dir)
        self.run_tool(str(self.dir / "Pkg-Test-Q4-00001-of-00002.gguf"), "--extra-drop", r"blk\.2\.")
        f = gguf_reader.GGUFFile(self.dir / "Pkg-Test-Q4-noPLE.gguf")
        self.assertNotIn("blk.2.ffn_down_exps.weight", [t.name for t in f.tensors])

    def test_verify_passes(self):
        shard1, _ = make_pkg(self.dir)
        self.run_tool(str(shard1), "--verify")
        f = gguf_reader.GGUFFile(self.dir / "Pkg-Test-Q4-noPLE.gguf")
        self.assertEqual(len(f.tensors), len(KEPT))

    # ------------------------------------------------------------------ the refusal paths
    def test_refuses_overwrite_and_force(self):
        shard1, _ = make_pkg(self.dir)
        self.run_tool(str(shard1))
        out = self.dir / "Pkg-Test-Q4-noPLE.gguf"
        before = out.stat().st_size
        with self.assertRaises(SystemExit):
            SP.main([str(shard1)])
        self.assertEqual(out.stat().st_size, before)
        self.run_tool(str(shard1), "--force")

    def test_missing_shard(self):
        shard1, _ = make_pkg(self.dir)
        (self.dir / "Pkg-Test-Q4-00002-of-00002.gguf").unlink()
        with self.assertRaises(SystemExit) as cm:
            SP.main([str(shard1)])
        self.assertIn("Pkg-Test-Q4-00002-of-00002.gguf", str(cm.exception))

    def test_dry_run_writes_nothing(self):
        shard1, _ = make_pkg(self.dir)
        self.run_tool(str(shard1), "--dry-run")
        self.assertFalse((self.dir / "Pkg-Test-Q4-noPLE.gguf").exists())

    def test_no_table_is_an_error(self):
        build_gguf(self.dir / "Already-NoPLE.gguf", [("general.architecture", ("str", "qwen4exp"))],
                   [("token_embd.weight", (8,), F32, f32(*[1.0] * 8))])
        with self.assertRaises(SystemExit) as cm:
            SP.main([str(self.dir / "Already-NoPLE.gguf")])
        self.assertIn("nothing to strip", str(cm.exception))

    def test_truncated_header_is_an_error(self):
        shard1, _ = make_pkg(self.dir)
        raw = shard1.read_bytes()
        shard1.write_bytes(raw[:20])
        with self.assertRaises(SystemExit) as cm:
            SP.main([str(shard1)])
        self.assertIn("incomplete download", str(cm.exception))

    def test_truncated_tensor_data_is_an_error(self):
        shard1, _ = make_pkg(self.dir)
        shard2 = self.dir / "Pkg-Test-Q4-00002-of-00002.gguf"
        shard2.write_bytes(shard2.read_bytes()[:-8])   # the header parses; the last tensor is short
        with self.assertRaises(SystemExit) as cm:
            SP.main([str(shard1)])
        self.assertIn("ends past the file", str(cm.exception))

    # ------------------------------------------------------------------ kv_spans in the shared reader
    def test_kv_spans_cover_the_kv_section(self):
        shard1, _ = make_pkg(self.dir)
        f = gguf_reader.GGUFFile(shard1)
        raw = shard1.read_bytes()
        spans = sorted(f.kv_spans.values())
        self.assertEqual(spans[0][0], 24)             # magic + version + tensor_count + kv_count
        for (_, end), (start, _) in zip(spans, spans[1:]):
            self.assertEqual(end, start)              # the entries tile the section with no gaps
        key_len = struct.unpack("<Q", raw[24:32])[0]
        self.assertEqual(raw[32:32 + key_len], b"general.architecture")


if __name__ == "__main__":
    unittest.main()
