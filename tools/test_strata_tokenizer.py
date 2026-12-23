"""Tests for tools/strata_tokenizer.py: llama.cpp's reference vectors, the piece cache (0.1.41: the ids are the ones the
merge loop gives, cache cold, warm or switched off), the incremental prompt encoder, which must give exactly the
ids of a plain encode, and the gemma4 (SPM-style) pre-tokenizer - hard-exact parity with llama.cpp's own tokenizer
on the vectors embedded below, built from third_party/strata-llama and cross-checked against bench/gemma4.

    python -m unittest tools.test_strata_tokenizer -v

The real qwen35 vocabulary comes from $STRATA_TOKENIZER (a pack's tokenizer/ directory) when set, else from llama.cpp's
`models/ggml-vocab-qwen35.gguf` next to the gguf-py the tools use ($STRATA_GGUF_PY, third_party/llama.cpp); the
tests that need it are skipped without one.  The chat template's USER_DEFINED tokens (`<think>`, `<tool_call>`,
...) are added to the llama.cpp vocabulary, which does not have them, as the pack's has.  The gemma4 vocabulary
comes from $STRATA_GEMMA4_GGUF (a gemma4 GGUF, metadata only); those tests skip without one, and the rules that
need no vocabulary run on a toy gemma4 tokenizer in Gemma4Rules.
"""
from __future__ import annotations

import json
import os
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import strata_tokenizer as ST  # noqa: E402

ADDED = ["<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
         "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"]


def vocab_gguf() -> Path | None:
    cands = [os.environ.get("STRATA_GGUF_PY"), ROOT / "third_party" / "llama.cpp" / "gguf-py", "/opt/llama.cpp/gguf-py"]
    for c in cands:
        if c and (Path(c).parent / "models" / "ggml-vocab-qwen35.gguf").is_file():
            return Path(c).parent / "models" / "ggml-vocab-qwen35.gguf"
    return None


def load_tokenizer():
    pack = os.environ.get("STRATA_TOKENIZER")
    if pack and (Path(pack) / "vocab.json").is_file():
        t = Path(pack)
        vocab = json.loads((t / "vocab.json").read_text(encoding="utf-8"))
        tokens = [None] * len(vocab)
        for s, i in vocab.items():
            tokens[i] = s
        return ST.Tokenizer(tokens, (t / "merges.txt").read_text(encoding="utf-8").split("\n"),
                            json.loads((t / "token_type.json").read_text()))
    path = vocab_gguf()
    return None if path is None else gguf_tokenizer(path)


def gguf_tokenizer(path):
    """llama.cpp's qwen35 vocabulary with the template's added tokens: the one its test vectors were made with."""
    from gguf_reader import GGUFFile
    md = GGUFFile(path).metadata
    tokens, types = list(md["tokenizer.ggml.tokens"]), list(md["tokenizer.ggml.token_type"])
    for s in ADDED:
        if s not in tokens:
            tokens.append(s)
            types.append(4)
    return ST.Tokenizer(tokens, list(md["tokenizer.ggml.merges"]), types)


def gemma4_gguf() -> Path | None:
    """A gemma4 GGUF ($STRATA_GEMMA4_GGUF), the vocabulary the embedded oracle vectors were built from; None skips."""
    p = os.environ.get("STRATA_GEMMA4_GGUF")
    return Path(p) if p and Path(p).is_file() else None


def byte_tokenizer(specials: list[str]) -> ST.Tokenizer:
    """A vocabulary of the 256 byte tokens and `specials` (CONTROL), no merges: small enough to build per test."""
    tokens = [ST.BYTE_TO_UNICODE[b] for b in range(256)] + specials
    return ST.Tokenizer(tokens, [], [1] * 256 + [3] * len(specials))


WORDS = ["the", "tokenizer", " ", "  ", "\n", "\n\n", "\t", "def", "f(x):", "return", "x", "==", "->", "café",
         "你好", "\U0001f600", "é", "1234", "don't", "I'm", "<|im_", "<think", "</", "tool", "_call>",
         " ", "\r\n", "Hello,", "world!", "<", ">", "|", "      ", "x" * 70]


def random_text(rnd: random.Random, n: int, specials=()) -> str:
    parts = []
    for _ in range(n):
        parts.append(rnd.choice(WORDS) if not specials or rnd.random() > 0.05 else rnd.choice(specials))
        if rnd.random() < 0.5:
            parts.append(" ")
    return "".join(parts)


def conversation_prompts(template, rnd: random.Random) -> list[tuple[str, str]]:
    """Rendered prompts, in the order a server would see them, from clients that grow a conversation turn after turn,
    use tools, send images, change the start of the prompt, edit an earlier turn, send a shorter conversation, and
    interleave with each other: (what happens, prompt)."""
    out: list[tuple[str, str]] = []
    specials = ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_response>"]
    weather = [{"type": "function", "function": {"name": "get_weather", "description": "Get the weather",
                                                  "parameters": {"type": "object", "properties": {
                                                      "city": {"type": "string"}}, "required": ["city"]}}}]

    def add(what, msgs, tools=None, **kw):
        out.append((what, template.render(msgs, tools=tools, **kw)))

    # several turns, with unicode, a literal special token inside the text, and reasoning kept or not
    msgs = [{"role": "system", "content": "Be brief. Réponds en français si on te parle en français."}]
    for turn in range(6):
        msgs.append({"role": "user", "content": random_text(rnd, 60, specials) + " é你\U0001f600 " * turn})
        add(f"turn {turn}", msgs)
        answer = {"role": "assistant", "content": random_text(rnd, 30)}
        if turn % 2:
            answer["reasoning_content"] = random_text(rnd, 30)
        msgs.append(answer)
    grown = list(msgs)

    # tools: definitions, a call, its response, then a following turn
    tmsgs = [{"role": "user", "content": "Weather in Oslo?"}]
    add("tools 1", tmsgs, weather)
    tmsgs += [{"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {
        "name": "get_weather", "arguments": {"city": "Oslo"}}}]},
        {"role": "tool", "content": "{\"temp\": 3}", "name": "get_weather"}]
    add("tools 2", tmsgs, weather)
    tmsgs += [{"role": "assistant", "content": "3 degrees."}, {"role": "user", "content": "And in Bergen? " * 20}]
    add("tools 3", tmsgs, weather)

    # images: one per user turn, the placeholder tokens are specials
    imsgs = []
    for turn in range(3):
        imsgs.append({"role": "user", "content": [{"type": "image", "source": f"img{turn}"},
                                                   {"type": "text", "text": f"What is on picture {turn}?"}]})
        add(f"images {turn}", imsgs)
        imsgs.append({"role": "assistant", "content": "A cat."})

    # the start of the prompt changes (a thinking level, a system message), then the old conversation grows again
    add("effort changed", grown, reasoning_effort="low")
    add("system changed", [dict(grown[0], content=grown[0]["content"] + " Be kind.")] + grown[1:])
    grown.append({"role": "user", "content": "one more question"})
    add("grown again", grown)

    # an earlier turn edited, then a conversation that got shorter, then the full one again
    edited = list(grown)
    edited[3] = dict(edited[3], content=edited[3]["content"] + " (edited)")
    add("edited", edited)
    add("shorter", grown[:5])
    add("empty user", [{"role": "user", "content": ""}])
    add("full again", grown)
    return out


class Oracle(unittest.TestCase):
    """llama.cpp's own tokenizer test vectors for qwen35."""

    def test_llama_cpp_vectors(self):
        path = vocab_gguf()
        if path is None or not path.with_suffix(".gguf.inp").is_file():
            self.skipTest("llama.cpp's ggml-vocab-qwen35.gguf test vectors are not here")
        tk = gguf_tokenizer(path)                  # not $STRATA_TOKENIZER: the vectors belong to this vocabulary
        inp = path.with_suffix(".gguf.inp").read_text(encoding="utf-8").split("\n__ggml_vocab_test__\n")
        out = path.with_suffix(".gguf.out").read_text(encoding="utf-8").split("\n")
        n = 0
        for text, want in zip(inp, out):
            if text.endswith("\n__ggml_vocab_test__"):
                text = text[:-len("\n__ggml_vocab_test__")]
            self.assertEqual(tk.encode(text), [int(x) for x in want.split()], repr(text[:40]))
            n += 1
        self.assertGreater(n, 40)


class Marks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tk = load_tokenizer()
        if cls.tk is None:
            raise unittest.SkipTest("no tokenizer (set STRATA_TOKENIZER or STRATA_GGUF_PY)")

    def test_marks(self):
        text = "a<|im_start|>user\nhi<|im_end|>\n<think>\n"
        ids, marks = self.tk.encode_marked(text, parse_special=True)
        self.assertEqual(ids, self.tk.encode(text, parse_special=True))
        self.assertEqual([m[0] for m in marks], [text.index("user"), text.index("<|im_end|>") + len("<|im_end|>"),
                                                  len(text) - 1])
        for end, n in marks:                            # each mark: the ids of the text up to it
            self.assertEqual(ids[:n], self.tk.encode(text[:end], parse_special=True))


class Prompts(unittest.TestCase):
    """PromptEncoder: the ids of a plain encode, whatever the earlier prompts were."""

    @classmethod
    def setUpClass(cls):
        cls.tk = load_tokenizer()
        if cls.tk is None:
            raise unittest.SkipTest("no tokenizer (set STRATA_TOKENIZER or STRATA_GGUF_PY)")
        from serve.frontend import ChatTemplate
        cls.template = ChatTemplate(ROOT / "serve" / "chat_template.jinja")

    def check(self, enc, text):
        self.assertEqual(enc.encode(text), self.tk.encode(text, parse_special=True))

    def test_chat_golden(self):
        cases = json.loads((ROOT / "serve" / "chat_golden.json").read_text(encoding="utf-8"))
        enc = ST.PromptEncoder(self.tk)
        for c in cases + cases:                         # the second round finds its own earlier prompts
            if c.get("rendered"):
                with self.subTest(case=c["name"]):
                    self.check(enc, c["rendered"])

    def test_conversations(self):
        for seed in range(3):
            prompts = conversation_prompts(self.template, random.Random(seed))
            wants = [self.tk.encode(prompt, parse_special=True) for _, prompt in prompts]
            for keep in (1, 2, 4):
                enc = ST.PromptEncoder(self.tk, keep=keep)
                for (what, prompt), want in zip(prompts, wants):
                    with self.subTest(seed=seed, keep=keep, what=what):
                        self.assertEqual(enc.encode(prompt), want)

    def test_growing_turn_reuses_the_previous_prompt(self):
        enc = ST.PromptEncoder(self.tk)
        msgs = [{"role": "user", "content": "first question " * 50}]
        prev = ""
        for turn in range(4):
            prompt = self.template.render(msgs)
            self.check(enc, prompt)
            if turn:
                self.assertGreater(enc.last_reused, len(prev) - 100)
            prev = prompt
            msgs += [{"role": "assistant", "content": f"answer {turn}"}, {"role": "user", "content": f"question {turn}"}]

    def test_prefix_of_an_earlier_prompt_and_unrelated_prompts(self):
        enc = ST.PromptEncoder(self.tk, keep=2)
        a = self.template.render([{"role": "user", "content": "first question " * 50}])
        b = self.template.render([{"role": "user", "content": "another conversation"}])
        c = self.template.render([{"role": "user", "content": "a third one"}])
        for text in (a, a[:len(a) // 2], b, c, a, a + "tail", "", "<|im_end|>", "<|im_end|><|im_end|>x"):
            with self.subTest(text=text[:30]):
                self.check(enc, text)

    def test_a_read_only_encode_gives_the_ids_and_stores_nothing(self):
        enc = ST.PromptEncoder(self.tk)
        a = self.template.render([{"role": "user", "content": "first question " * 50}])
        enc.encode(a)
        kept = list(enc.entries)
        for text in (a + "<|im_start|>user\nand a follow-up<|im_end|>\n", a[:len(a) // 2], "<|im_end|>x",
                     self.template.render([{"role": "user", "content": "another conversation"}])):
            with self.subTest(text=text[:30]):
                self.assertEqual(enc.encode(text, store=False), self.tk.encode(text, parse_special=True))
                self.assertTrue(enc.entries == kept, "a read-only encode wrote an entry")
        self.assertEqual(enc.encode(a + "tail", store=False), self.tk.encode(a + "tail", parse_special=True))
        self.assertGreater(enc.last_reused, len(a) // 2)

    def test_the_returned_ids_are_the_callers(self):
        enc = ST.PromptEncoder(self.tk)
        text = "<|im_start|>user\nhi<|im_end|>\n" + "and a tail longer than the look-ahead margin. " * 3
        want = self.tk.encode(text, parse_special=True)
        got = enc.encode(text)
        got[0] = -1                                     # inside the part the next call takes from this one
        got.append(-1)
        self.assertEqual(enc.encode(text), want)
        self.assertGreater(enc.last_reused, 0)


class Margin(unittest.TestCase):
    """A special literal that is a prefix of a longer one: cutting at the shorter one's end without the look-ahead
    margin would give different ids."""

    def test_longer_literal_past_the_common_prefix(self):
        tk = byte_tokenizer(["<|a|>", "<|a|>zz"])
        enc = ST.PromptEncoder(tk)
        first = "x<|a|>y" + "<|a|>" * 3 + "q"
        self.assertEqual(enc.encode(first), tk.encode(first, parse_special=True))
        second = "x<|a|>y" + "<|a|>" * 3 + "zz"             # shares everything up to the last <|a|>
        got = enc.encode(second)
        self.assertEqual(got, tk.encode(second, parse_special=True))
        self.assertEqual(got[-1], tk.special_tokens["<|a|>zz"])
        self.assertGreater(enc.last_reused, 0)              # the earlier boundaries were still reused

    def test_literal_ending_inside_another(self):
        tk = byte_tokenizer(["<|a|>", "b<|a|>c"])
        enc = ST.PromptEncoder(tk)
        for text in ("zzb<|a|>d", "zzb<|a|>c", "zzb<|a|>cz<|a|>", "zzb<|a|>cz<|a|>b<|a|>c"):
            with self.subTest(text=text):
                self.assertEqual(enc.encode(text), tk.encode(text, parse_special=True))

    def test_random_specials(self):
        """Literals that extend or end inside one another, texts that change right after one of them."""
        rnd = random.Random(3)

        def word(lo, hi):
            return "".join(rnd.choice("<|ab>") for _ in range(rnd.randint(lo, hi)))
        for trial in range(60):
            a, b = word(2, 4), word(2, 4)
            lits = sorted({a, a + word(1, 3), b, word(1, 2) + b + word(0, 2)})
            tk = byte_tokenizer(lits)
            enc = ST.PromptEncoder(tk, keep=3)
            pieces = lits + [x[:rnd.randint(1, len(x))] for x in lits] + ["x", "y", "a", "|"]
            base = "".join(rnd.choice(pieces) for _ in range(60))
            for _ in range(30):
                cut = rnd.randint(0, len(base))
                text = base[:cut] + "".join(rnd.choice(pieces) for _ in range(rnd.randint(0, 6)))
                self.assertEqual(enc.encode(text), tk.encode(text, parse_special=True), (lits, text))
                if rnd.random() < 0.3:
                    base = text + base[cut:]


class CommonPrefix(unittest.TestCase):
    def test_against_a_loop(self):
        rnd = random.Random(5)
        for _ in range(500):
            a = "".join(rnd.choice("ab") for _ in range(rnd.randint(0, 9000)))
            k = rnd.randint(0, len(a))
            b = a[:k] + rnd.choice(["", "c", "cd"]) + a[k:k + rnd.randint(0, 50)]
            want = 0
            while want < min(len(a), len(b)) and a[want] == b[want]:
                want += 1
            self.assertEqual(ST.common_prefix_len(a, b), want)
            self.assertEqual(ST.common_prefix_len(b, a), want)



def toy() -> ST.Tokenizer:
    base = [ST.BYTE_TO_UNICODE[b] for b in range(256)]
    merges = ["t h", "th e", "i n", "a n", "an d", "Ġ t", "Ġt h", "Ġth e", "e r", "o n"]
    merges = [m.replace("Ġ", ST.BYTE_TO_UNICODE[32]) for m in merges]
    tokens = list(base)
    for m in merges:
        a, b = m.split(" ")
        tokens.append(a + b)
    return ST.Tokenizer(tokens, merges)


class PieceCache(unittest.TestCase):
    def test_same_ids_cold_warm_and_off(self):
        rng = random.Random(7)
        words = ["the", "and", "in", "on", "there", "other", "x" * 70, "你好", "def", "return", "\n\n", "  "]
        text = "".join(rng.choice(words) + rng.choice([" ", "", "\n", "\t"]) for _ in range(3000))
        a = toy()
        a.PIECE_CACHE_MAX = 0
        want = a.encode(text)
        b = toy()
        cold = b.encode(text)
        warm = b.encode(text)
        self.assertEqual(cold, want)
        self.assertEqual(warm, want)
        self.assertGreater(len(b._piece_ids), 0)
        self.assertEqual(b.decode(warm), text)

    def test_the_cache_is_bounded(self):
        t = toy()
        t.PIECE_CACHE_MAX = 5
        t.encode(" ".join("w%d" % i for i in range(100)))
        self.assertLessEqual(len(t._piece_ids), 5)


class ByteCache(unittest.TestCase):
    def test_decode_before_encode_cold_and_warm(self):
        t = toy()
        text = "café 日本語 🙂\r\n\x00"
        ids = list(text.encode("utf-8"))  # toy's first 256 token IDs are the raw bytes
        self.assertEqual(t.decode(ids, errors="strict"), text)
        self.assertEqual(t.decode(ids, errors="strict"), text)
        self.assertEqual(t.decode([]), "")
        for i in range(256):
            self.assertEqual(t.token_bytes(i), bytes([i]))

    def test_invalid_ids_before_and_after_cache_use(self):
        t = toy()
        for _ in range(2):
            for i in (-1, len(t.tokens), len(t.tokens) + 100):
                with self.assertRaises(IndexError):
                    t.token_bytes(i)
            self.assertEqual(t.token_bytes(65), b"A")

    def test_instances_with_different_vocabularies_stay_independent(self):
        tokens = [ST.BYTE_TO_UNICODE[b] for b in range(256)]
        a, b = ST.Tokenizer(tokens, []), ST.Tokenizer(tokens[::-1], [])
        text = "the café 日本語 🙂\n"
        for t in (a, b, a, b):
            expected = [t.ids[ST.BYTE_TO_UNICODE[byte]] for byte in text.encode("utf-8")]
            self.assertEqual(t.encode(text), expected)
            self.assertEqual(t.decode(expected, errors="strict"), text)
        self.assertEqual(a.token_bytes(0), b"\x00")
        self.assertEqual(b.token_bytes(0), b"\xff")

    def test_shared_tokenizer_concurrent_first_decode(self):
        import threading
        from concurrent.futures import ThreadPoolExecutor
        t = toy()
        texts = ["café", "日本語", "🙂\r\n", "\x00plain"]
        barrier = threading.Barrier(len(texts))
        def decode(text):
            ids = list(text.encode("utf-8"))
            barrier.wait(timeout=5)
            for _ in range(100):
                if t.decode(ids, errors="strict") != text:
                    raise AssertionError("concurrent decode changed the text")
            return text
        with ThreadPoolExecutor(len(texts)) as pool:
            self.assertEqual(list(pool.map(decode, texts)), texts)


def toy_spm() -> ST.Tokenizer:
    """A minimal SPM-style (gemma4) vocabulary: ▁ stands for a space, the merges run on raw characters (no
    GPT-2 byte alphabet), the base characters are tokens like in a real SPM vocabulary (every merge's two
    sides must be tokens), all 256 <0xXX> byte tokens are there for the fallback, and the special-token
    classes include what llama.cpp's end-of-generation text list overrides (llama-vocab.cpp L2886-2909:
    `<|tool_response>` is type 4 yet EOG-demoted; L2999-3027: `</s>` is demoted to NORMAL outright).
    Small enough to build per test; the real 262144-token vocabulary is what Gemma4Parity checks against."""
    tokens = ["\u2581", "the", "\u2581the", "cat", "\n", "\n\n",
              "t", "h", "e", "th", "c", "a",
              "<eos>", "<|tool_response>", "<|tool_call>", "</s>"]
    types = [1] * 12 + [3, 4, 4, 4]
    merges = ["\u2581 the", "t h", "th e"]
    tokens += ["<0x%02X>" % b for b in range(256)]
    types += [6] * 256
    return ST.Tokenizer(tokens, merges, types, "gemma4")


class Gemma4Rules(unittest.TestCase):
    """The gemma4 (SPM-style) rules on a vocabulary small enough to hold in the test - what splits, what
    merges, how an all-newline piece is looked up whole, how an unknown piece falls back to <0xXX>, how
    ▁ and byte tokens decode, and which specials the EOG text-list override leaves.  No GGUF needed."""

    def setUp(self):
        self.tk = toy_spm()

    def test_the_pattern_is_newlines_only_and_spaces_become_blocks(self):
        self.assertEqual(ST.GEMMA4_PATTERN, r"[^\n]+|[\n]+")
        self.assertEqual(self.tk._split("a\n\nb"), ["a", "\n\n", "b"])
        self.assertEqual(self.tk._split("a b"), ["a\u2581b"])       # escape_whitespaces runs BEFORE the split

    def test_the_pre_tokenizer_kind_and_the_spm_flag(self):
        self.assertEqual(ST.pre_tokenizer_kind("gemma4"), "gemma4")
        self.assertTrue(self.tk.spm)
        self.assertFalse(ST.Tokenizer(["x"], [], None, "qwen35").spm)

    def test_merges_run_on_raw_utf8_no_byte_alphabet(self):
        # " the" normalizes to "▁the"; t+h, th+e and ▁+the build it - and no GPT-2 byte map is involved
        self.assertEqual(self.tk.encode(" the"), [2])
        self.assertEqual(self.tk.encode("the cat"), [1, 0, 10, 11, 6])

    def test_an_all_newline_piece_is_looked_up_whole_first(self):
        self.assertEqual(self.tk.encode("\n"), [4])
        self.assertEqual(self.tk.encode("\n\n"), [5])
        self.assertEqual(self.tk.encode("\n\n\n"), [4, 4, 4])        # not a token: BPE, and newlines never merge

    def test_an_unknown_piece_falls_back_to_byte_tokens(self):
        self.assertEqual(self.tk.encode("\x00"), [16])                # <0x00>
        self.assertEqual(self.tk.encode("z"), [16 + ord("z")])
        self.assertEqual(self.tk.token_bytes(16), b"\x00")

    def test_decode_turns_blocks_back_to_space_and_byte_tokens_back_to_bytes(self):
        self.assertEqual(self.tk.token_bytes(2), b" the")
        self.assertEqual(self.tk.decode([2, 4]), " the\n")
        self.assertEqual(self.tk.decode([16, 16 + ord("z")]), "\x00z")

    def test_special_token_classes_and_the_eog_override(self):
        def f(s):   # what F mode must give for a string with no merges firing on it: each character a token
            return [self.tk.ids[c] if c in self.tk.ids else 16 + ord(c) for c in s]   # if it has one, else <0xXX>
        self.assertEqual(self.tk.encode("<eos>", parse_special=True), [12])     # type 3: parse_special only
        self.assertEqual(self.tk.encode("<eos>"), f("<eos>"))
        self.assertEqual(self.tk.encode("<|tool_response>", parse_special=True), [13])
        self.assertEqual(self.tk.encode("<|tool_response>"), f("<|tool_response>"))   # type 4, EOG-demoted
        self.assertEqual(self.tk.encode("<|tool_call>", parse_special=True), [14])
        self.assertEqual(self.tk.encode("<|tool_call>"), [14])         # type 4, not in the EOG list: always
        self.assertEqual(self.tk.encode("</s>", parse_special=True), f("</s>"))    # demoted to NORMAL (L2999)
        self.assertEqual(self.tk.encode("</s>"), f("</s>"))
        self.assertEqual(self.tk.max_special_len, len("<|tool_response>"))


GEMMA4_ORACLE = [
    ('The quick brown fox jumps over the lazy dog.',
     [818, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761],
     [818, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761],
     'The quick brown fox jumps over the lazy dog.'),
    ('Describe how a candle makes light, from the wick drawing up melted wax to the flame glowing above it. Explain what happens when you blow it out, and say one thing about the smoke that rises before the flame dies. Then compare it to what happens after a summer rain, when the air is heavy with water.',
     [82858, 1217, 496, 27311, 3590, 2214, 236764, 699, 506, 97434, 10314, 872, 47925, 22642, 531, 506, 27400, 39622, 2787, 625, 236761, 42085, 1144, 9439, 1056, 611, 13949, 625, 855, 236764, 532, 1879, 886, 3210, 1003, 506, 16947, 600, 33358, 1680, 506, 27400, 5822, 236761, 4298, 10769, 625, 531, 1144, 9439, 1308, 496, 5312, 6927, 236764, 1056, 506, 2634, 563, 7274, 607, 1813, 236761],
     [82858, 1217, 496, 27311, 3590, 2214, 236764, 699, 506, 97434, 10314, 872, 47925, 22642, 531, 506, 27400, 39622, 2787, 625, 236761, 42085, 1144, 9439, 1056, 611, 13949, 625, 855, 236764, 532, 1879, 886, 3210, 1003, 506, 16947, 600, 33358, 1680, 506, 27400, 5822, 236761, 4298, 10769, 625, 531, 1144, 9439, 1308, 496, 5312, 6927, 236764, 1056, 506, 2634, 563, 7274, 607, 1813, 236761],
     'Describe how a candle makes light, from the wick drawing up melted wax to the flame glowing above it. Explain what happens when you blow it out, and say one thing about the smoke that rises before the flame dies. Then compare it to what happens after a summer rain, when the air is heavy with water.'),
    ('Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost.',
     [13111, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761],
     [13111, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761],
     'Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost.'),
    ('Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. The next morning she would walk the shore again, counting the bottles and notes the tide had left behind.',
     [13111, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 669, 2148, 5597, 1304, 1093, 3727, 506, 20015, 1570, 236764, 23513, 506, 22727, 532, 8687, 506, 38268, 1053, 2378, 4977, 236761],
     [13111, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 7685, 9137, 506, 40916, 24508, 506, 12019, 15158, 236764, 532, 506, 1638, 549, 57751, 6641, 625, 699, 506, 15659, 236761, 669, 20596, 31167, 506, 24032, 618, 901, 25829, 8990, 506, 12377, 236764, 532, 506, 31025, 7971, 506, 4945, 528, 496, 1944, 3826, 2260, 236761, 3763, 506, 990, 506, 11544, 529, 506, 5148, 9177, 236764, 506, 2260, 691, 2587, 532, 506, 549, 57751, 1053, 8731, 531, 157256, 236761, 669, 2148, 5597, 1304, 1093, 3727, 506, 20015, 1570, 236764, 23513, 506, 22727, 532, 8687, 506, 38268, 1053, 2378, 4977, 236761],
     'Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. Every evening the ferry crossed the narrow bay, and the same gulls followed it from the pier. The captain counted the containers as they rolled onto the deck, and the mate wrote the numbers in a small green book. By the time the lights of the town appeared, the book was full and the gulls had gone to roost. The next morning she would walk the shore again, counting the bottles and notes the tide had left behind.'),
    ('',
     [],
     [],
     ''),
    (' ',
     [236743],
     [236743],
     ' '),
    ('   ',
     [139],
     [139],
     '   '),
    ('\n',
     [107],
     [107],
     '\n'),
    ('\n\n',
     [108],
     [108],
     '\n\n'),
    ('\n\n\n',
     [109],
     [109],
     '\n\n\n'),
    ('\t',
     [255968],
     [255968],
     '\t'),
    ('\t\t',
     [255969],
     [255969],
     '\t\t'),
    ('a\n\nb\n\nc',
     [236746, 108, 236763, 108, 236755],
     [236746, 108, 236763, 108, 236755],
     'a\n\nb\n\nc'),
    ('line1\r\nline2',
     [1257, 236770, 251, 107, 1257, 236778],
     [1257, 236770, 251, 107, 1257, 236778],
     'line1\r\nline2'),
    ('  \n  ',
     [138, 107, 138],
     [138, 107, 138],
     '  \n  '),
    ('end with newline\n',
     [643, 607, 100837, 107],
     [643, 607, 100837, 107],
     'end with newline\n'),
    ('  leading and trailing spaces  ',
     [138, 26016, 532, 45330, 9952, 138],
     [138, 26016, 532, 45330, 9952, 138],
     '  leading and trailing spaces  '),
    ('trail ',
     [144938, 236743],
     [144938, 236743],
     'trail '),
    (' lead',
     [2080],
     [2080],
     ' lead'),
    ('text with  double  spaces',
     [1005, 607, 138, 7902, 138, 35220],
     [1005, 607, 138, 7902, 138, 35220],
     'text with  double  spaces'),
    ('Xin chào thế giới!',
     [72610, 36355, 21121, 32025, 236888],
     [72610, 36355, 21121, 32025, 236888],
     'Xin chào thế giới!'),
    ('Tiếng Việt có dấu: ăâđêôơư',
     [30284, 83130, 33154, 4032, 73536, 236787, 109963, 237130, 237015, 237041, 237124, 237427, 237090],
     [30284, 83130, 33154, 4032, 73536, 236787, 109963, 237130, 237015, 237041, 237124, 237427, 237090],
     'Tiếng Việt có dấu: ăâđêôơư'),
    ('àảãáạ ẲẴẮẶ ằẳẵắ ẹẻẽế ồổỗố ờởỡớ ỳỷỹý ợ ở ừửữự',
     [236937, 237267, 237029, 236898, 237200, 236743, 255423, 253378, 245760, 245738, 236743, 238252, 239246, 241373, 237751, 205396, 238825, 238106, 237222, 236743, 237707, 237908, 238688, 237290, 165706, 237785, 239731, 237317, 236743, 239898, 240267, 239638, 237274, 236743, 237423, 14520, 236743, 237932, 238104, 237668, 237644],
     [236937, 237267, 237029, 236898, 237200, 236743, 255423, 253378, 245760, 245738, 236743, 238252, 239246, 241373, 237751, 205396, 238825, 238106, 237222, 236743, 237707, 237908, 238688, 237290, 165706, 237785, 239731, 237317, 236743, 239898, 240267, 239638, 237274, 236743, 237423, 14520, 236743, 237932, 238104, 237668, 237644],
     'àảãáạ ẲẴẮẶ ằẳẵắ ẹẻẽế ồổỗố ờởỡớ ỳỷỹý ợ ở ừửữự'),
    ('Đường_link_underscore_and-dashes',
     [237703, 9098, 236779, 2883, 236779, 139158, 236779, 624, 236772, 236753, 20562],
     [237703, 9098, 236779, 2883, 236779, 139158, 236779, 624, 236772, 236753, 20562],
     'Đường_link_underscore_and-dashes'),
    ('Đặng Văn Ambition - mixed scripts and 123',
     [237703, 49340, 77510, 20663, 804, 753, 9726, 32524, 532, 236743, 236770, 236778, 236800],
     [237703, 49340, 77510, 20663, 804, 753, 9726, 32524, 532, 236743, 236770, 236778, 236800],
     'Đặng Văn Ambition - mixed scripts and 123'),
    ('Hello\nWorld',
     [9259, 107, 14447],
     [9259, 107, 14447],
     'Hello\nWorld'),
    ('one\ntwo\neast\nseven',
     [811, 107, 13498, 107, 42147, 107, 47526],
     [811, 107, 13498, 107, 42147, 107, 47526],
     'one\ntwo\neast\nseven'),
    ('para one\n\npara two\n\n\npara three',
     [16847, 886, 108, 16847, 1156, 109, 16847, 1806],
     [16847, 886, 108, 16847, 1156, 109, 16847, 1806],
     'para one\n\npara two\n\n\npara three'),
    ('text\n\n\n\n\nmore text',
     [1005, 111, 5576, 1816],
     [1005, 111, 5576, 1816],
     'text\n\n\n\n\nmore text'),
    ('\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n',
     [137],
     [137],
     '\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n'),
    ('\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n',
     [137, 107],
     [137, 107],
     '\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n'),
    ('\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n',
     [137, 115],
     [137, 115],
     '\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n'),
    ('\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n',
     [137, 137, 108],
     [137, 137, 108],
     '\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n'),
    ('\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n',
     [137, 137, 137, 113],
     [137, 137, 137, 113],
     '\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n'),
    ('\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n \n',
     [137, 236743, 107],
     [137, 236743, 107],
     '\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n \n'),
    ('\n \n',
     [107, 236743, 107],
     [107, 236743, 107],
     '\n \n'),
    ('x\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\ny',
     [236781, 136, 236762],
     [236781, 136, 236762],
     'x\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\ny'),
    ('def f():\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n    return 1',
     [2063, 517, 6141, 137, 140, 2060, 236743, 236770],
     [2063, 517, 6141, 137, 140, 2060, 236743, 236770],
     'def f():\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n    return 1'),
    ('\r\n\r\n\r\n\r\n\r\n\r\n\r\n\r\n\r\n\r\n\r\n\r\n\r\n\r\n\r\n\r\n\r\n\r\n\r\n\r\n',
     [251, 107, 251, 107, 251, 107, 251, 107, 251, 107, 251, 107, 251, 107, 251, 107, 251, 107, 251, 107, 251, 107, 251, 107, 251, 107, 251, 107, 251, 107, 251, 107, 251, 107, 251, 107, 251, 107, 251, 107],
     [251, 107, 251, 107, 251, 107, 251, 107, 251, 107, 251, 107, 251, 107, 251, 107, 251, 107, 251, 107, 251, 107, 251, 107, 251, 107, 251, 107, 251, 107, 251, 107, 251, 107, 251, 107, 251, 107, 251, 107],
     '\r\n\r\n\r\n\r\n\r\n\r\n\r\n\r\n\r\n\r\n\r\n\r\n\r\n\r\n\r\n\r\n\r\n\r\n\r\n\r\n'),
    ('def f(x):\n    return x * 2  # comment\n',
     [2063, 517, 236769, 236781, 1473, 107, 140, 2060, 1123, 808, 236743, 236778, 138, 236865, 5739, 107],
     [2063, 517, 236769, 236781, 1473, 107, 140, 2060, 1123, 808, 236743, 236778, 138, 236865, 5739, 107],
     'def f(x):\n    return x * 2  # comment\n'),
    ('```python\nfor i in range(10):\n    print(i)\n```',
     [2717, 6719, 107, 1708, 858, 528, 2644, 236769, 236770, 236771, 1473, 107, 140, 1995, 236769, 236747, 236768, 107, 2717],
     [2717, 6719, 107, 1708, 858, 528, 2644, 236769, 236770, 236771, 1473, 107, 140, 1995, 236769, 236747, 236768, 107, 2717],
     '```python\nfor i in range(10):\n    print(i)\n```'),
    ('SELECT * FROM users WHERE id = 42;',
     [12874, 808, 10912, 5089, 17347, 1846, 578, 236743, 236812, 236778, 236793],
     [12874, 808, 10912, 5089, 17347, 1846, 578, 236743, 236812, 236778, 236793],
     'SELECT * FROM users WHERE id = 42;'),
    ('a[i] = a[i] + delta  # tensor code',
     [236746, 236840, 236747, 236842, 578, 496, 236840, 236747, 236842, 900, 19649, 138, 236865, 18441, 3393],
     [236746, 236840, 236747, 236842, 578, 496, 236840, 236747, 236842, 900, 19649, 138, 236865, 18441, 3393],
     'a[i] = a[i] + delta  # tensor code'),
    ("x = {'key': [1, 2, 3], 'flag': True}",
     [236781, 578, 16923, 2478, 2632, 870, 236770, 236764, 236743, 236778, 236764, 236743, 236800, 1604, 756, 16213, 2632, 6288, 236783],
     [236781, 578, 16923, 2478, 2632, 870, 236770, 236764, 236743, 236778, 236764, 236743, 236800, 1604, 756, 16213, 2632, 6288, 236783],
     "x = {'key': [1, 2, 3], 'flag': True}"),
    ('😀🚀🇺🇸',
     [242398, 242015, 243721, 243912],
     [242398, 242015, 243721, 243912],
     '😀🚀🇺🇸'),
    ('emoji mixed với tiếng Việt 😀 end',
     [67906, 9726, 7907, 42122, 33154, 163543, 1345],
     [67906, 9726, 7907, 42122, 33154, 163543, 1345],
     'emoji mixed với tiếng Việt 😀 end'),
    ('👨\u200d👩\u200d👦\u200d👦\u200d👧',
     [243874, 237243, 243767, 237243, 244990, 237243, 244990, 237243, 244814],
     [243874, 237243, 243767, 237243, 244990, 237243, 244990, 237243, 244814],
     '👨\u200d👩\u200d👦\u200d👦\u200d👧'),
    ('é combining accent',
     [236744, 238288, 26614, 23690],
     [236744, 238288, 26614, 23690],
     'é combining accent'),
    ('naïve café façade precomposed',
     [1789, 238527, 560, 33443, 96008, 877, 138107],
     [1789, 238527, 560, 33443, 96008, 877, 138107],
     'naïve café façade precomposed'),
    ('你好，世界！',
     [144626, 236900, 12811, 237354],
     [144626, 236900, 12811, 237354],
     '你好，世界！'),
    ('日本語のテスト文章です',
     [94951, 236945, 88733, 30886, 3652],
     [94951, 236945, 88733, 30886, 3652],
     '日本語のテスト文章です'),
    ('한글 텍스트입니다',
     [237384, 239723, 236743, 243007, 34718, 15245],
     [237384, 239723, 236743, 243007, 34718, 15245],
     '한글 텍스트입니다'),
    ('مرحبا بالعالم',
     [236873, 150345, 107602, 17193],
     [236873, 150345, 107602, 17193],
     'مرحبا بالعالم'),
    ('עברית שלום',
     [237438, 104154, 237270, 14755, 42737],
     [237438, 104154, 237270, 14755, 42737],
     'עברית שלום'),
    ('λ x. x + 1',
     [237253, 1123, 236761, 1123, 900, 236743, 236770],
     [237253, 1123, 236761, 1123, 900, 236743, 236770],
     'λ x. x + 1'),
    ('ǅǆ DŽ Latin extended',
     [437, 371, 437, 372, 622, 239641, 16403, 9239],
     [437, 371, 437, 372, 622, 239641, 16403, 9239],
     'ǅǆ DŽ Latin extended'),
    ('¡¡¿? ¿¡ inverted',
     [238631, 238631, 237665, 236881, 7196, 238631, 52580],
     [238631, 238631, 237665, 236881, 7196, 238631, 52580],
     '¡¡¿? ¿¡ inverted'),
    ('«quoted» “smart quotes” ‘single’',
     [237179, 148758, 237167, 999, 32306, 12657, 236919, 2141, 18999, 236858],
     [237179, 148758, 237167, 999, 32306, 12657, 236919, 2141, 18999, 236858],
     '«quoted» “smart quotes” ‘single’'),
    ('<|image|>',
     [258880],
     [236820, 236909, 3304, 111038],
     '<|image|>'),
    ('before <|image|> after',
     [15849, 236743, 258880, 1308],
     [15849, 655, 236909, 3304, 111038, 1308],
     'before <|image|> after'),
    ('<|tool_call>search<|tool_response>',
     [48, 2305, 50],
     [48, 2305, 236820, 236909, 13205, 236779, 6275, 236813],
     '<|tool_call>search<|tool_response>'),
    ('<|think|>reasoning<|turn|>',
     [98, 27388, 522, 236820, 236909, 887, 111038],
     [236820, 236909, 36345, 111038, 27388, 522, 236820, 236909, 887, 111038],
     '<|think|>reasoning<|turn|>'),
    ('<unk> <pad> <bos> <eos> <mask>',
     [3, 236743, 0, 236743, 2, 236743, 1, 236743, 4],
     [236820, 4984, 236813, 655, 13039, 236813, 655, 46757, 236813, 655, 211827, 236813, 655, 1080, 236813],
     '<unk> <pad> <bos> <eos> <mask>'),
    ('<|image|><|audio|><|video|><image|><audio|>',
     [258880, 258881, 258884, 258882, 258883],
     [236820, 236909, 3304, 236909, 1798, 236909, 20156, 236909, 1798, 236909, 10540, 236909, 1798, 3304, 236909, 1798, 20156, 111038],
     '<|image|><|audio|><|video|><image|><audio|>'),
    ('text with <|im_star near miss',
     [1005, 607, 655, 236909, 548, 236779, 7991, 3541, 4305],
     [1005, 607, 655, 236909, 548, 236779, 7991, 3541, 4305],
     'text with <|im_star near miss'),
    ('<|channel>commentary<channel|>',
     [100, 13486, 835, 101],
     [100, 13486, 835, 101],
     '<|channel>commentary<channel|>'),
    ('\x00\x01\x7f control bytes',
     [238, 249732, 251541, 2256, 17234],
     [238, 249732, 251541, 2256, 17234],
     '\x00\x01\x7f control bytes'),
    ('a\x00b',
     [236746, 238, 236763],
     [236746, 238, 236763],
     'a\x00b'),
    ('▁literal block character',
     [37087, 3355, 2872],
     [37087, 3355, 2872],
     ' literal block character'),
    ('▁▁ double block',
     [139, 7902, 3355],
     [139, 7902, 3355],
     '   double block'),
    ('a\xa0b non-breaking space',
     [236746, 432, 398, 236763, 1908, 236772, 28384, 2557],
     [236746, 432, 398, 236763, 1908, 236772, 28384, 2557],
     'a\xa0b non-breaking space'),
    ('\u2028\u2029 line separators',
     [464, 366, 406, 464, 366, 407, 1757, 69717],
     [464, 366, 406, 464, 366, 407, 1757, 69717],
     '\u2028\u2029 line separators'),
    ('mixed\x0bvertical tab\x0cform feed',
     [63258, 249, 24417, 6937, 250, 845, 4387],
     [63258, 249, 24417, 6937, 250, 845, 4387],
     'mixed\x0bvertical tab\x0cform feed'),
    ('1234567890',
     [236770, 236778, 236800, 236812, 236810, 236825, 236832, 236828, 236819, 236771],
     [236770, 236778, 236800, 236812, 236810, 236825, 236832, 236828, 236819, 236771],
     '1234567890'),
    ('0.5, 3.14159, 1e10, -42',
     [236771, 236761, 236810, 236764, 236743, 236800, 236761, 236770, 236812, 236770, 236810, 236819, 236764, 236743, 236770, 236744, 236770, 236771, 236764, 753, 236812, 236778],
     [236771, 236761, 236810, 236764, 236743, 236800, 236761, 236770, 236812, 236770, 236810, 236819, 236764, 236743, 236770, 236744, 236770, 236771, 236764, 753, 236812, 236778],
     '0.5, 3.14159, 1e10, -42'),
    ('0123456789012345678901234567890123456789012345678901234567890123456789012345678901234567890123456789',
     [236771, 236770, 236778, 236800, 236812, 236810, 236825, 236832, 236828, 236819, 236771, 236770, 236778, 236800, 236812, 236810, 236825, 236832, 236828, 236819, 236771, 236770, 236778, 236800, 236812, 236810, 236825, 236832, 236828, 236819, 236771, 236770, 236778, 236800, 236812, 236810, 236825, 236832, 236828, 236819, 236771, 236770, 236778, 236800, 236812, 236810, 236825, 236832, 236828, 236819, 236771, 236770, 236778, 236800, 236812, 236810, 236825, 236832, 236828, 236819, 236771, 236770, 236778, 236800, 236812, 236810, 236825, 236832, 236828, 236819, 236771, 236770, 236778, 236800, 236812, 236810, 236825, 236832, 236828, 236819, 236771, 236770, 236778, 236800, 236812, 236810, 236825, 236832, 236828, 236819, 236771, 236770, 236778, 236800, 236812, 236810, 236825, 236832, 236828, 236819],
     [236771, 236770, 236778, 236800, 236812, 236810, 236825, 236832, 236828, 236819, 236771, 236770, 236778, 236800, 236812, 236810, 236825, 236832, 236828, 236819, 236771, 236770, 236778, 236800, 236812, 236810, 236825, 236832, 236828, 236819, 236771, 236770, 236778, 236800, 236812, 236810, 236825, 236832, 236828, 236819, 236771, 236770, 236778, 236800, 236812, 236810, 236825, 236832, 236828, 236819, 236771, 236770, 236778, 236800, 236812, 236810, 236825, 236832, 236828, 236819, 236771, 236770, 236778, 236800, 236812, 236810, 236825, 236832, 236828, 236819, 236771, 236770, 236778, 236800, 236812, 236810, 236825, 236832, 236828, 236819, 236771, 236770, 236778, 236800, 236812, 236810, 236825, 236832, 236828, 236819, 236771, 236770, 236778, 236800, 236812, 236810, 236825, 236832, 236828, 236819],
     '0123456789012345678901234567890123456789012345678901234567890123456789012345678901234567890123456789'),
    ('xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx',
     [130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 56936],
     [130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 130987, 56936],
     'xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx'),
    ('supercalifragilisticexpialidocious supercalifragilisticexpialidocious supercalifragilisticexpialidocious supercalifragilisticexpialidocious supercalifragilisticexpialidocious supercalifragilisticexpialidocious supercalifragilisticexpialidocious supercalifragilisticexpialidocious ',
     [12666, 1653, 584, 16100, 543, 3316, 4212, 706, 547, 100466, 2393, 1653, 584, 16100, 543, 3316, 4212, 706, 547, 100466, 2393, 1653, 584, 16100, 543, 3316, 4212, 706, 547, 100466, 2393, 1653, 584, 16100, 543, 3316, 4212, 706, 547, 100466, 2393, 1653, 584, 16100, 543, 3316, 4212, 706, 547, 100466, 2393, 1653, 584, 16100, 543, 3316, 4212, 706, 547, 100466, 2393, 1653, 584, 16100, 543, 3316, 4212, 706, 547, 100466, 2393, 1653, 584, 16100, 543, 3316, 4212, 706, 547, 100466, 236743],
     [12666, 1653, 584, 16100, 543, 3316, 4212, 706, 547, 100466, 2393, 1653, 584, 16100, 543, 3316, 4212, 706, 547, 100466, 2393, 1653, 584, 16100, 543, 3316, 4212, 706, 547, 100466, 2393, 1653, 584, 16100, 543, 3316, 4212, 706, 547, 100466, 2393, 1653, 584, 16100, 543, 3316, 4212, 706, 547, 100466, 2393, 1653, 584, 16100, 543, 3316, 4212, 706, 547, 100466, 2393, 1653, 584, 16100, 543, 3316, 4212, 706, 547, 100466, 2393, 1653, 584, 16100, 543, 3316, 4212, 706, 547, 100466, 236743],
     'supercalifragilisticexpialidocious supercalifragilisticexpialidocious supercalifragilisticexpialidocious supercalifragilisticexpialidocious supercalifragilisticexpialidocious supercalifragilisticexpialidocious supercalifragilisticexpialidocious supercalifragilisticexpialidocious '),
    ('The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. ',
     [818, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761, 669, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761, 669, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761, 669, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761, 669, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761, 669, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761, 669, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761, 669, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761, 669, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761, 669, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761, 669, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761, 669, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761, 669, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761, 669, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761, 669, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761, 669, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761, 669, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761, 669, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761, 669, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761, 669, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761, 236743],
     [818, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761, 669, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761, 669, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761, 669, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761, 669, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761, 669, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761, 669, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761, 669, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761, 669, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761, 669, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761, 669, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761, 669, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761, 669, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761, 669, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761, 669, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761, 669, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761, 669, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761, 669, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761, 669, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761, 669, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761, 236743],
     'The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. '),
]


class Gemma4Parity(unittest.TestCase):
    """Hard-exact parity with the oracle above: encode must equal the reference ids token-for-token, in
    both special-token modes, and decode must equal the reference detokenization.  Skipped without
    $STRATA_GEMMA4_GGUF; the rules themselves are tested without any vocabulary in Gemma4Rules."""

    @classmethod
    def setUpClass(cls):
        path = gemma4_gguf()
        if path is None:
            raise unittest.SkipTest("no gemma4 GGUF (set STRATA_GEMMA4_GGUF)")
        cls.tk = ST.Tokenizer.from_gguf(path)

    def test_from_gguf_derives_the_gemma4_rule(self):
        # the GGUF carries no tokenizer.ggml.pre; the rule comes from the model name (llama-vocab.cpp L2110)
        self.assertEqual(self.tk.pre, "gemma4")
        self.assertTrue(self.tk.spm)
        self.assertEqual(len(self.tk.tokens), 262144)
        self.assertEqual(len(self.tk.ranks), 514906)
        self.assertEqual(self.tk.special_ids["tokenizer.ggml.bos_token_id"], 2)
        self.assertEqual(self.tk.special_ids["tokenizer.ggml.eos_token_id"], 1)

    def test_encode_matches_the_oracle_token_for_token(self):
        for i, (text, t_ids, f_ids, _d) in enumerate(GEMMA4_ORACLE):
            with self.subTest(i=i, text=text[:40]):
                self.assertEqual(self.tk.encode(text, parse_special=True), t_ids)
                self.assertEqual(self.tk.encode(text), f_ids)

    def test_decode_matches_the_oracle(self):
        for i, (text, _t, _f, d) in enumerate(GEMMA4_ORACLE):
            with self.subTest(i=i, text=text[:40]):
                self.assertEqual(self.tk.decode(self.tk.encode(text, parse_special=True)), d)

    def test_round_trip(self):
        # decode maps \u2581 back to ' ', so a text that CONTAINS a literal \u2581 does not survive it
        # (it comes back with spaces - the oracle's D records say exactly that, and
        # test_decode_matches_the_oracle pins it); every other text must round-trip exactly.
        checked = 0
        for i, (text, _t, _f, _d) in enumerate(GEMMA4_ORACLE):
            if "\u2581" in text:
                continue
            with self.subTest(i=i, text=text[:40]):
                self.assertEqual(self.tk.decode(self.tk.encode(text, parse_special=True)), text)
            checked += 1
        self.assertEqual(checked, len(GEMMA4_ORACLE) - 2)

    def test_a_literal_block_is_lossy(self):
        self.assertEqual(self.tk.decode(self.tk.encode("\u2581x", parse_special=True)), " x")

    def test_special_token_classes(self):
        # type 3 = parse_special only; type 4 = always, except the EOG text-list override; `</s>` = never
        spec = self.tk.special_tokens
        self.assertEqual(spec["<|tool_response>"], 50)
        self.assertNotIn("</s>", spec)                                 # demoted to NORMAL (llama-vocab.cpp L2999)
        for t, i in spec.items():
            ty = self.tk.token_types[i]
            with self.subTest(token=t):
                if ty == 3:
                    self.assertEqual(self.tk.encode(t, parse_special=True), [i])
                    self.assertNotEqual(self.tk.encode(t), [i])        # never matched without parse_special
                elif t != "<|tool_response>":
                    self.assertEqual(self.tk.encode(t), [i])           # type 4 matches in both modes
                    self.assertEqual(self.tk.encode(t, parse_special=True), [i])
                else:
                    self.assertEqual(self.tk.encode(t, parse_special=True), [i])
                    self.assertNotEqual(self.tk.encode(t), [i])        # EOG-demoted: split without parse_special

    def test_encode_adds_no_bos(self):
        # mirror qwen: add_bos is True in the GGUF, but encode() never prepends one (the template does)
        self.assertEqual(self.tk.encode(""), [])
        self.assertNotEqual(self.tk.encode("hello")[:1], [2])
        self.assertNotEqual(self.tk.encode("hello", parse_special=True)[:1], [2])

    def test_the_reference_dumps(self):
        # bench/gemma4 (gitignored): llama.cpp's own tokenizer over the four parity prompts
        prompts = ROOT / "bench" / "gemma4" / "prompts"
        dumps = ROOT / "bench" / "gemma4" / "dumps"
        if not (prompts / "short.txt").is_file() or not (dumps / "short.ids").is_file():
            self.skipTest("bench/gemma4 reference dumps are not here")
        for name in ("short", "medium", "swa_before", "swa_cross"):
            text = (prompts / ("%s.txt" % name)).read_text(encoding="utf-8")
            line = (dumps / ("%s.ids" % name)).read_text(encoding="utf-8").splitlines()[0]
            self.assertTrue(line.startswith("prompt: "), line[:40])
            want = [int(x) for x in line[len("prompt: "):].split()]
            with self.subTest(name):
                self.assertEqual(self.tk.encode(text, parse_special=True), want)

    def test_the_pack_is_self_describing(self):
        # extract() must ship the gemma4 rule with the pack: a reader that only sees the files rebuilds
        # the same tokenizer (the server reads tokenizer.json's "pre" to pick the rule)
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            cfg = ST.extract(gemma4_gguf(), d)
            self.assertEqual(cfg["pre"], "gemma4")
            self.assertEqual(cfg["model"], "gemma4")
            self.assertEqual(cfg["pre_pattern"], ST.GEMMA4_PATTERN)
            self.assertFalse(cfg["add_bos_token"])
            self.assertEqual(cfg["merges_format"], "json")           # 465 merges carry newlines; a line cannot
            files = {p.name: p.read_bytes() for p in (Path(d) / "tokenizer").iterdir()}
            tk2 = ST.tokenizer_from_files(files)
            self.assertTrue(tk2.spm)
            for text in ("Hello, world!", "the\n\nthe", "<|tool_response>", "\n" * 40, "\x00\x01"):
                with self.subTest(text=text[:30]):
                    self.assertEqual(tk2.encode(text, parse_special=True), self.tk.encode(text, parse_special=True))
                    self.assertEqual(tk2.encode(text), self.tk.encode(text))


if __name__ == "__main__":
    unittest.main()


class PreTokenizerType(unittest.TestCase):
    """P4 (Qwen4 prep): an unknown tokenizer.ggml.pre is refused, never split with another model's rule.  The types that were
    accepted before (qwen35, an empty one, anything starting with deepseek) still build and split exactly as they did."""

    def test_known_types(self):
        self.assertEqual(ST.pre_tokenizer_kind("qwen35"), "qwen35")
        self.assertEqual(ST.pre_tokenizer_kind(None), "qwen35")
        self.assertEqual(ST.pre_tokenizer_kind(""), "qwen35")
        self.assertEqual(ST.pre_tokenizer_kind("qwen4"), "qwen35")    # the preview's vocab and merges are Qwen3.8's
        self.assertEqual(ST.pre_tokenizer_kind("gemma4"), "gemma4")   # the SPM-style rule (Gemma4Rules/Gemma4Parity)
        for p in ("deepseek3", "deepseek-v3", "deepseek-llm", "deepseek41"):
            self.assertEqual(ST.pre_tokenizer_kind(p), "deepseek3", p)

    def test_unknown_types_are_refused_with_the_name(self):
        for p in ("qwen2", "qwen3", "default", "gpt2", "llama-bpe", "joyai-llm", "Qwen35", " qwen35"):
            with self.subTest(p):
                self.assertIsNone(ST.pre_tokenizer_kind(p))
                with self.assertRaises(ST.UnknownPreTokenizer) as cm:
                    ST.Tokenizer([chr(i) for i in range(4)], [], None, p)
                self.assertIn(repr(p), str(cm.exception))
                self.assertIsInstance(cm.exception, ValueError)       # callers that catch ValueError keep working

    def test_from_gguf_refuses_an_unknown_type(self):
        import tempfile
        sys.path.insert(0, str(ROOT / "third_party" / "strata-gguf-py"))
        from strata_gguf import GGUFWriter

        def pack(path, model, pre, tokens, merges, types=None):
            """A tokenizer-only GGUF, written with the writer the tools use (the old tools/gguf_writer.py is gone
            with the slim-down).  `pre` None writes no tokenizer.ggml.pre key at all."""
            w = GGUFWriter(path, "test")
            w.add_string("tokenizer.ggml.model", model)
            if pre is not None:
                w.add_string("tokenizer.ggml.pre", pre)
            w.add_array("tokenizer.ggml.tokens", tokens)
            if types is not None:
                w.add_array("tokenizer.ggml.token_type", types)
            w.add_array("tokenizer.ggml.merges", merges)
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.close()
            return path

        with tempfile.TemporaryDirectory() as d:
            p = pack(Path(d) / "x.gguf", "gpt2", "llama-bpe", ["a", "b"], ["a b"])
            with self.assertRaises(ST.UnknownPreTokenizer):
                ST.Tokenizer.from_gguf(p)
            # qwen4 is the qwen35 rule, so it builds and splits as qwen35 did
            q = pack(Path(d) / "q.gguf", "gpt2", "qwen4", ["a", "b", "ab"], ["a b"])
            ok = ST.Tokenizer.from_gguf(q)
            self.assertEqual(ok.pre, "qwen4")
            self.assertFalse(ok.spm)
            self.assertEqual(ok.encode("ab"), [2])
            # a gemma4 GGUF carries no tokenizer.ggml.pre: the rule is derived from the model name, and the
            # pack then reads back as gemma4 (llama-vocab.cpp L2110, L2232-2235)
            g = pack(Path(d) / "g.gguf", "gemma4", None,
                     ["\u2581", "the", "\u2581the", "t", "h", "e", "th", "<0x00>", "<|tool_response>"],
                     ["\u2581 the", "t h", "th e"], [1, 1, 1, 1, 1, 1, 1, 6, 4])
            gk = ST.Tokenizer.from_gguf(g)
            self.assertEqual(gk.pre, "gemma4")
            self.assertTrue(gk.spm)
            self.assertEqual(gk.encode(" the"), [2])                  # merges on raw characters, no byte alphabet
            self.assertEqual(gk.encode("\x00"), [7])                  # <0x00> byte fallback
            self.assertEqual(gk.encode("<|tool_response>", parse_special=True), [8])
            self.assertEqual(gk.encode("<|tool_response>"), [3, 5, 5])   # EOG-demoted; "t" and "e" are tokens here

    def test_accepted_types_split_as_before(self):
        rnd = random.Random(7)
        toks = [chr(i) for i in range(32, 127)] + ["\n", "\t", "你", "好"]
        text = "".join(rnd.choice(toks) for _ in range(400)) + "Hello, World 123 你好\n\n  x_y"
        a = ST.Tokenizer(toks, [], None, "qwen35")
        self.assertEqual(a._split(text), ST.regex.compile(ST.QWEN35_PATTERN).findall(text))
        self.assertEqual(ST.Tokenizer(toks, [], None, None)._split(text), a._split(text))
        self.assertEqual(ST.Tokenizer(toks, [], None, "")._split(text), a._split(text))
        d = ST.Tokenizer(toks, [], None, "deepseek3")
        seq = [ST.regex.compile(x) for x in ST.DEEPSEEK3_PATTERNS]
        self.assertEqual(d._split(text), ST._sequence_findall(seq, text))
        self.assertEqual(ST.Tokenizer(toks, [], None, "deepseek-v3")._split(text), d._split(text))
