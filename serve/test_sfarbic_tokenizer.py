"""serve/test_sfarbic_tokenizer.py - the run's tokenizer when the model is ONE file (sfarbic, tools/sfarbic.py).

A sfarbic run config has no tokenizer/ directory: the tokenizer (and the model's chat template) ride inside the
file's TAG_TOKEN section.  What this pins:

  * config_sfarbic finds the --sfarbic path in the engine args (both spellings);
  * the config's "tokenizer" key pointing AT the .sfarbic file loads the tokenizer from inside it;
  * with no tokenizer directory, the engine args' --sfarbic is the fallback that names it;
  * the tokenizer/ directory flow is unchanged (same Tokenizer, the template stays a path);
  * --engine strata with neither is still refused; the mock engine still falls back to the byte tokenizer.

The mini sfarbic here is hand-built (header + one TAG_TOKEN section, the way tools/sfarbic.py writes it): no
numpy, no fixture build, milliseconds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import struct
import tempfile
import types
import unittest

from serve import server


TOKEN_FILES = {
    "vocab.json": json.dumps({"<|endoftext|>": 0, "a": 1, "b": 2, "ab": 3}).encode("utf-8"),
    "merges.txt": b"a b",
    "token_type.json": json.dumps([3, 0, 0, 0]).encode("utf-8"),
    "tokenizer.json": json.dumps({"pre": "qwen35", "special_ids": {"eos": 0}}).encode("utf-8"),
    "chat_template.jinja": b"{% for m in messages %}{{ m.role }}: {{ m.content }}{% endfor %}",
}


def mini_sfarbic(path: pathlib.Path, files: dict = TOKEN_FILES) -> pathlib.Path:
    """A one-section sfarbic: the 4096 B header (magic, version 1, one TAG_TOKEN entry) + the section."""
    blob = bytearray()
    for name in sorted(files):
        nb = name.encode("utf-8")
        blob += struct.pack("<I", len(nb)) + nb + struct.pack("<Q", len(files[name])) + files[name]
    off = 4096
    head = bytearray(4096)
    head[:8] = b"SFARBIC\0"
    struct.pack_into("<III", head, 8, 1, 0, 1)                       # version, flags, n_sections
    struct.pack_into("<IIQQ", head, 24, 6, 0, off, len(blob))        # the TAG_TOKEN entry
    struct.pack_into("<Q", head, 4024, off + len(blob))              # file_size
    head[4032:4096] = hashlib.sha256(b"mini").hexdigest().encode()   # the fingerprint
    path.write_bytes(bytes(head) + bytes(blob))
    return path


def ns(**kw):
    return types.SimpleNamespace(**kw)


class SfarbicTokenizerTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = pathlib.Path(self._tmp.name)
        self.sf = mini_sfarbic(self.dir / "mini.sfarbic")
        self.ap = argparse.ArgumentParser()

    def tearDown(self):
        self._tmp.cleanup()

    def test_config_sfarbic_finds_the_flag(self):
        self.assertEqual(server.config_sfarbic({"args": ["--sfarbic", str(self.sf)]}), self.sf)
        self.assertEqual(server.config_sfarbic({"args": ["--sfarbic=" + str(self.sf)]}), self.sf)
        self.assertEqual(server.config_sfarbic({"args": ["--pack", "/p", "--sfarbic", str(self.sf)]}), self.sf)
        self.assertIsNone(server.config_sfarbic({"args": ["--pack", "/p"]}))
        self.assertIsNone(server.config_sfarbic({}))

    def test_the_tokenizer_key_pointing_at_the_file(self):
        a = ns(engine="strata", tokenizer=str(self.sf))
        tok, _tcfg, tpl_path, tpl_text = server.load_run_tokenizer(a, {}, self.ap)
        self.assertEqual(tok.encode("ab"), [3])                      # the merge from inside the file
        self.assertEqual(tok.encode("a"), [1])
        self.assertIsNone(tpl_path)
        self.assertIn("messages", tpl_text)                          # the model's own template, as text

    def test_the_engine_args_name_the_file(self):
        # no tokenizer/ directory (a sfarbic run has none): the args' --sfarbic says where the tokenizer is
        a = ns(engine="strata", tokenizer=str(self.dir / "no-such-dir"))
        tok, _tcfg, _tpl_path, tpl_text = server.load_run_tokenizer(a, {"args": ["--sfarbic", str(self.sf)]}, self.ap)
        self.assertEqual(tok.encode("ab"), [3])
        self.assertIn("messages", tpl_text)

    def test_the_directory_flow_is_unchanged(self):
        d = self.dir / "tokenizer"
        d.mkdir()
        (d / "vocab.json").write_text(json.dumps({"<|endoftext|>": 0, "a": 1, "b": 2, "ab": 3}), encoding="utf-8")
        (d / "merges.txt").write_text("a b", encoding="utf-8")
        (d / "token_type.json").write_text(json.dumps([3, 0, 0, 0]), encoding="utf-8")
        (d / "tokenizer.json").write_text(json.dumps({"pre": "qwen35"}), encoding="utf-8")
        a = ns(engine="strata", tokenizer=str(d))
        tok, _tcfg, tpl_path, tpl_text = server.load_run_tokenizer(a, {}, self.ap)
        self.assertEqual(tok.encode("ab"), [3])
        self.assertEqual(tpl_path, d / "chat_template.jinja")        # the template stays a path (the caller
        self.assertFalse(tpl_path.exists())                          # falls back to the default when absent)
        self.assertIsNone(tpl_text)

    def test_a_missing_tokenizer_is_still_refused(self):
        a = ns(engine="strata", tokenizer=str(self.dir / "no-such-dir"))
        with self.assertRaises(SystemExit):
            server.load_run_tokenizer(a, {}, self.ap)

    def test_the_mock_engine_falls_back_to_the_byte_tokenizer(self):
        a = ns(engine="mock", tokenizer=str(self.dir / "no-such-dir"))
        tok, _tcfg, _tpl_path, _tpl_text = server.load_run_tokenizer(a, {}, self.ap)
        self.assertEqual(tok.encode("ab"), [ord("a"), ord("b")])


if __name__ == "__main__":
    unittest.main(verbosity=2)
