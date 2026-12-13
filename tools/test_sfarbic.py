"""tools/test_sfarbic.py - the sfarbic v1 format on the synthetic fixture (tools/sfarbic_fixture.py): no real
model, no GPU.  What it pins:

  * gguf -> sfarbic -> gguf -> sfarbic: every tensor payload byte-equal at every step (native tensors verbatim,
    dense tensors in their stored type, experts re-encoded from the arena with the table's types, NVFP4 tails
    back as .scale tensors, fused tensors split and re-split identically);
  * the index rows and the expert table identical across the round trip (the table's GGUF-offset columns name
    the source file's own offsets, so they are compared as (layer, types, arena offset, blob) + the header's
    n_expert/total);
  * no PLE tensor anywhere in a sfarbic (sfarbic is always noPLE);
  * the header fingerprint stable for the same source (two packs of one model are byte-identical);
  * section alignment (every section 4096-aligned, the header's file_size true);
  * iq_pack.py --sfarbic emits ONE file, and the pack folder path still works;
  * the tokenizer loads straight out of the file (Tokenizer.from_sfarbic == Tokenizer.from_gguf).

    python -m unittest tools.test_sfarbic -v      (or: python tools/test_sfarbic.py)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import gguf_reader as G  # noqa: E402
import iq_pack as IP  # noqa: E402
import sfarbic as SF  # noqa: E402
import sfarbic_fixture as FIX  # noqa: E402
import strata_tokenizer as ST  # noqa: E402


def gguf_tensors(path):
    """{name: (TensorInfo, payload bytes)} of a GGUF file."""
    g = G.GGUFFile(path)
    out = {}
    with open(path, "rb") as f:
        for t in g.tensors:
            f.seek(g.data_start + t.offset)
            out[t.name] = (t, f.read(t.expected_bytes()))
    return g, out


def index_rows(sfarbic_path):
    text = SF.section_bytes(sfarbic_path, SF.read_header(sfarbic_path), SF.TAG_INDEX).decode("utf-8")
    return [ln.split() for ln in text.splitlines() if ln and not ln.startswith("#")]


def table_semantics(sfarbic_path):
    """The expert table without the columns that name the SOURCE file's offsets (they differ between a model's
    own GGUF and a rebuilt one): the header's n_expert/total, and per layer (l, gu, d, arena offset, blob)."""
    hdr = SF.read_header(sfarbic_path)
    text = SF.section_bytes(sfarbic_path, hdr, SF.TAG_TABLE).decode("utf-8")
    head = text.splitlines()[0]
    sem = {"head": head.split("(n_expert ")[1].split(",")[0], "rows": []}
    for ln in text.splitlines()[1:]:
        if not ln:
            continue
        f = ln.split()
        sem["rows"].append(tuple(f[:5]))
    return sem


def run_iq_pack(*args):
    return subprocess.run([sys.executable, str(ROOT / "tools" / "iq_pack.py"), *map(str, args)],
                          capture_output=True, text=True)


class SfarbicTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.dir = pathlib.Path(cls._tmp.name)
        cls.fixture = FIX.build(cls.dir / "fixture.gguf")
        cls.s1 = cls.dir / "one.sfarbic"
        rc = SF.to_sfarbic(cls.fixture, cls.s1)
        assert rc == 0, "to_sfarbic failed"
        cls.g2dir = cls.dir / "gguf2"
        rc = SF.to_gguf(cls.s1, cls.g2dir)
        assert rc == 0, "to_gguf failed"
        cls.g2 = cls.g2dir / "one.gguf"
        cls.s2 = cls.dir / "two.sfarbic"
        rc = SF.to_sfarbic(cls.g2, cls.s2)
        assert rc == 0, "second to_sfarbic failed"

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    # ------------------------------------------------------------------ the round trip
    FUSED_PARTS = {"attn_qkv_gate.weight": ("attn_qkv.weight", "attn_gate.weight"),
                   "hc_attn_down_inject.weight": ("hc_attn_down.weight", "hc_attn_inject.weight"),
                   "hc_ffn_down_inject.weight": ("hc_ffn_down.weight", "hc_ffn_inject.weight"),
                   "ssm_beta_alpha.weight": ("ssm_beta.weight", "ssm_alpha.weight")}

    def test_round_trip_tensor_payloads_byte_equal(self):
        _g1, t1 = gguf_tensors(self.fixture)
        _g2, t2 = gguf_tensors(self.g2)
        self.assertNotIn("per_layer_token_embd.weight", t2)          # the PLE table leaves
        self.assertNotIn("blk.3.ffn_gate_exps.weight", t2)           # the MTP block leaves
        # every fixture tensor except the PLE table and the MTP block comes back byte-equal; the fused names are
        # split into their parts (iq_pack's fused_rows: the first part takes the leading rows)
        for name, (_ti, payload) in t1.items():
            if name == "per_layer_token_embd.weight" or name.startswith("blk.3."):
                continue
            suffix = name.split(".", 2)[2] if name.startswith("blk.") else name
            if suffix in self.FUSED_PARTS:
                l = name.split(".")[1]
                n1, n2 = ("blk.%s.%s" % (l, p) for p in self.FUSED_PARTS[suffix])
                self.assertIn(n1, t2)
                self.assertIn(n2, t2)
                if suffix == "attn_qkv_gate.weight":                 # Q8_0 rows, split conv | value
                    cut = FIX.CONV * (FIX.N_EMBD // 32 * 34)
                    self.assertEqual(t2[n1][1], payload[:cut])
                    self.assertEqual(t2[n2][1], payload[cut:])
                elif suffix in ("hc_attn_down_inject.weight", "hc_ffn_down_inject.weight"):  # BF16 rows, split hc_lr | hc
                    cut = FIX.HC_LR * (FIX.HC * FIX.N_EMBD * 2)
                    self.assertEqual(t2[n1][1], payload[:cut])
                    self.assertEqual(t2[n2][1], payload[cut:])
                else:                                                # ssm_beta_alpha: F32 -> BF16 rows, compare values
                    src = np.frombuffer(payload, dtype="<f4")
                    for part, off in ((n1, 0), (n2, FIX.VHEADS)):
                        out = np.frombuffer(t2[part][1], dtype="<u2").astype(np.uint32) << 16
                        n = out.size
                        self.assertEqual(out.view(np.float32).tolist(),
                                         src[off * FIX.N_EMBD:off * FIX.N_EMBD + n].tolist())
                continue
            if suffix == "ffn_gate_inp_shexp.weight":   # F32 in the file, BF16 in the engine: compare values
                out = np.frombuffer(t2[name][1], dtype="<u2").astype(np.uint32) << 16
                self.assertEqual(out.view(np.float32).tolist(), np.frombuffer(payload, dtype="<f4").tolist())
                continue
            self.assertIn(name, t2, "%s missing from the rebuilt GGUF" % name)
            self.assertEqual(t2[name][1], payload, "%s differs after the round trip" % name)
        # the split names exist exactly once each, in every trunk layer
        for l in range(FIX.TRUNK):
            for part in ("attn_qkv.weight", "attn_gate.weight", "hc_attn_down.weight", "hc_attn_inject.weight",
                         "hc_ffn_down.weight", "hc_ffn_inject.weight", "ssm_beta.weight", "ssm_alpha.weight"):
                self.assertIn("blk.%d.%s" % (l, part), t2)
        # and the rebuilt GGUF carries nothing the fixture did not have (beyond the splits)
        expected = {n for n in t1 if n != "per_layer_token_embd.weight" and not n.startswith("blk.3.")}
        for l in range(FIX.TRUNK):
            expected -= {"blk.%d.%s" % (l, f) for f in self.FUSED_PARTS}
            expected |= {"blk.%d.%s" % (l, p) for parts in self.FUSED_PARTS.values() for p in parts}
        self.assertEqual(set(t2), expected)

    def test_round_trip_index_rows_identical(self):
        r1, r2 = index_rows(self.s1), index_rows(self.s2)
        self.assertEqual(r1, r2)
        self.assertTrue(r1)
        # the fused split shows up as shape-only native rows, the dense kinds where they belong
        kinds = {r[0]: r[2] for r in r1}
        self.assertEqual(kinds["blk.0.attn_qkv.weight"], "0")        # native (quantized)
        self.assertEqual(kinds["blk.0.hc_attn_down.weight"], "4")    # BF16
        self.assertEqual(kinds["blk.0.ssm_beta.weight"], "4")        # F32 -> exactly BF16
        self.assertEqual(kinds["blk.1.ple_conv1d.weight"], "3")      # F32 narrowed by the loader
        self.assertEqual(kinds["blk.2.ffn_gate_exps.scale"], "2")    # F32 as stored

    def test_round_trip_expert_table_identical(self):
        self.assertEqual(table_semantics(self.s1), table_semantics(self.s2))

    def test_expert_arena_byte_equal_to_experts_bin(self):
        # the arena is experts.bin: pack the fixture the classic way and compare byte for byte
        pack = self.dir / "pack"
        r = run_iq_pack("--gguf", self.fixture, "--out", pack, "--experts-bin")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        hdr = SF.read_header(self.s1)
        arena = SF.section_bytes(self.s1, hdr, SF.TAG_EXPERTS)
        self.assertEqual(arena, (pack / "experts.bin").read_bytes())

    def test_no_ple_anywhere(self):
        blob = self.s1.read_bytes()
        self.assertNotIn(b"per_layer_token_embd", blob)
        # the native section is a GGUF: parse it and check its directory too
        native_b = SF.section_bytes(self.s1, SF.read_header(self.s1), SF.TAG_NATIVE)
        npath = self.dir / "native.gguf"
        npath.write_bytes(native_b)
        g = G.GGUFFile(npath)
        self.assertNotIn("per_layer_token_embd.weight", {t.name for t in g.tensors})
        self.assertNotIn("blk.3.attn_qkv_gate.weight", {t.name for t in g.tensors})
        self.assertNotIn("split.count", g.metadata)

    def test_fingerprint_stable_and_deterministic(self):
        again = self.dir / "one_again.sfarbic"
        self.assertEqual(SF.to_sfarbic(self.fixture, again), 0)
        h1, h2 = SF.read_header(self.s1), SF.read_header(again)
        self.assertEqual(h1["fingerprint"], h2["fingerprint"])
        self.assertEqual(self.s1.read_bytes(), again.read_bytes())    # same source -> same file, byte for byte

    def test_header_and_alignment(self):
        hdr = SF.read_header(self.s1)
        self.assertEqual(hdr["version"], 1)
        self.assertEqual(len(hdr["entries"]), 6)
        self.assertEqual([t for t, _o, _s in hdr["entries"]],
                         [SF.TAG_NATIVE, SF.TAG_INDEX, SF.TAG_DENSE, SF.TAG_EXPERTS, SF.TAG_TABLE, SF.TAG_TOKEN])
        for _tag, off, size in hdr["entries"]:
            self.assertEqual(off % SF.SECTION_ALIGN, 0, "section at %d is not 4096-aligned" % off)
            self.assertGreaterEqual(off, SF.HEADER_SIZE)
        self.assertEqual(hdr["file_size"], self.s1.stat().st_size)
        self.assertEqual(len(hdr["fingerprint"]), 64)
        int(hdr["fingerprint"], 16)                                   # hex

    def test_tokenizer_from_the_file(self):
        tk_gguf = ST.Tokenizer.from_gguf(self.fixture)
        tk_file = ST.Tokenizer.from_sfarbic(self.s1)
        self.assertEqual(tk_file.tokens, tk_gguf.tokens)
        self.assertEqual(tk_file.ranks, tk_gguf.ranks)
        self.assertEqual(tk_file.special_ids, tk_gguf.special_ids)
        for s in ("hello world", "  spaced  ", "unicode: \u4f60\u597d"):
            self.assertEqual(tk_file.encode(s), tk_gguf.encode(s))
            self.assertEqual(tk_file.decode(tk_file.encode(s)), s)

    def test_conversions_record_rides_in_the_native_gguf(self):
        native_b = SF.section_bytes(self.s1, SF.read_header(self.s1), SF.TAG_NATIVE)
        npath = self.dir / "conv.gguf"
        npath.write_bytes(native_b)
        md = G.GGUFFile(npath).metadata
        conv = json.loads(md["sfarbic.conversions"])
        names = {r["name"] for r in conv["tensors"]}
        # ssm_beta/alpha were F32 with exactly-BF16 values: the exact conversion is recorded
        self.assertIn("blk.0.ssm_beta.weight", names)
        self.assertTrue(all(r["exact"] for r in conv["tensors"] if r["name"].startswith("blk.0.ssm_")))

    # ------------------------------------------------------------------ the CLIs
    def test_iq_pack_sfarbic_is_one_file(self):
        out = self.dir / "cli.sfarbic"
        r = run_iq_pack("--gguf", self.fixture, "--sfarbic", out, "--experts-bin")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertTrue(out.is_file())
        self.assertFalse(out.with_suffix(".part").exists())
        self.assertEqual(SF.read_header(out)["fingerprint"], SF.read_header(self.s1)["fingerprint"])
        # the pack folder path still works unchanged
        pack = self.dir / "pack_cli"
        r = run_iq_pack("--gguf", self.fixture, "--out", pack)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        for f in ("index.txt", "dense.bin", "native_experts.txt", "conversions.json", "tokenizer/vocab.json"):
            self.assertTrue((pack / f).is_file(), "pack folder is missing %s" % f)

    def test_sfarpic_cli_to_gguf_and_inspect(self):
        r = subprocess.run([sys.executable, str(ROOT / "tools" / "sfarbic.py"), "to-gguf", str(self.s1),
                            "--out", str(self.dir / "cli_gguf")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertTrue((self.dir / "cli_gguf" / "one.gguf").is_file())
        r = subprocess.run([sys.executable, str(ROOT / "tools" / "sfarbic.py"), "inspect", str(self.s1)],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("TAG_NATIVE", r.stdout)
        self.assertIn("fingerprint", r.stdout)

    def test_repacked_gguf_is_loadable_by_iq_pack(self):
        # the rebuilt GGUF packs again through the classic path: the arena matches the first sfarbic's
        pack = self.dir / "pack2"
        r = run_iq_pack("--gguf", self.g2, "--out", pack, "--experts-bin")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual((pack / "experts.bin").read_bytes(),
                         SF.section_bytes(self.s1, SF.read_header(self.s1), SF.TAG_EXPERTS))

    def test_prepare_sfarbic_is_one_file_and_inspect_accepts_it(self):
        # prepare.py --model --sfarbic, end to end on the fixture (no download: the shard and the mmproj are
        # pre-placed with their .done marks, the MTP draft pre-created).  The pack step ends in ONE file and the
        # run config's engine args use --sfarbic <file> instead of --pack/--native; the tokenizer key names the
        # file, so the server's from-sfarbic path reads it.
        import prepare as P
        data = self.dir / "prep"
        models = data / "models" / "SFX"
        models.mkdir(parents=True)
        shard = models / "sfx-SFX.gguf"
        shutil.copyfile(self.fixture, shard)
        sha = hashlib.sha256(shard.read_bytes()).hexdigest()
        shard.with_name(shard.name + ".done").write_text("sha256 %s\n" % sha, encoding="utf-8")
        mmproj = data / "models" / "mmproj-sfx.gguf"
        mmproj.write_bytes(b"mmproj-sfx")
        msha = hashlib.sha256(mmproj.read_bytes()).hexdigest()
        mmproj.with_name(mmproj.name + ".done").write_text("sha256 %s\n" % msha, encoding="utf-8")
        (data / "mtp" / "rt").mkdir(parents=True)
        (data / "mtp" / "rt" / "experts.bin").write_bytes(b"mtp")     # the draft is there: no fetch
        P.CATALOG["SFX"] = {"family": "sfx", "about": "test", "gb": 0.001}
        P.FAMILY["sfx"] = {"repo": "test/sfx", "file": "sfx-{q}.gguf", "shards": 1,
                           "mmproj": ("mmproj-sfx.gguf", mmproj.stat().st_size, msha), "tag": "", "name": "sfx-test"}
        P.REVISIONS["test/sfx"] = "0" * 40
        P.PINS["test/sfx"] = {"sfx-SFX.gguf": (shard.stat().st_size, sha)}
        for d, k in ((P.CATALOG, "SFX"), (P.FAMILY, "sfx"), (P.REVISIONS, "test/sfx"), (P.PINS, "test/sfx")):
            self.addCleanup(d.pop, k, None)
        cfg_out = P.ROOT / "strata-sfx.json"
        self.addCleanup(cfg_out.unlink, missing_ok=True)
        a = argparse.Namespace(model="SFX", data_dir=str(data), low_ram=False, sfarbic=True, context=4096,
                               port=0, no_vision=True, engine_path=None, force=True, backend="cuda", rocm=None)
        P.prepare_model(a)
        sf = data / "packs" / "sfx.sfarbic"
        self.assertTrue(sf.is_file(), "the pack step did not land the one file")
        r = subprocess.run([sys.executable, str(ROOT / "tools" / "sfarbic.py"), "inspect", str(sf)],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)        # inspect accepts it
        self.assertIn("TAG_TOKEN", r.stdout)
        cfg = json.loads(cfg_out.read_text(encoding="utf-8"))
        args = cfg["args"]
        self.assertEqual(args[:2], ["--sfarbic", str(sf)])            # --sfarbic, not --pack/--native
        self.assertNotIn("--pack", args)
        self.assertNotIn("--native", args)
        self.assertIn("--mtp", args)                                  # the MTP draft stays a separate flag
        self.assertEqual(cfg["tokenizer"], str(sf))                   # the tokenizer key names the file
        # the server's from-sfarbic path reads the tokenizer straight out of it
        tk = ST.Tokenizer.from_sfarbic(sf)
        self.assertEqual(tk.encode("hello"), ST.Tokenizer.from_gguf(self.fixture).encode("hello"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
