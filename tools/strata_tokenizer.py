"""tools/strata_tokenizer.py - the tokenizer, as the reference implementation of record.

WHY THIS EXISTS AND WHERE IT SITS.  The GGUF carries the whole tokenizer in metadata: `tokenizer.ggml.model`
= `gpt2`, 248,320 `tokens`, 247,587 `merges`, `token_type`, `pre` = `qwen35`, and a Jinja `chat_template`.
None of that needs the 35 GB of weights, so it is extracted into the pack's `tokenizer/` directory
(docs/pack-format.md §6) and this module is what reads it back.  A C++ port follows and is tested against
this one.

THE DECISIVE PROPERTY IS THE ROUND TRIP.  Byte-level BPE maps each BYTE to a printable unicode character so
that any UTF-8 input is representable with no UNK token.  Every failure mode of that mapping - the wrong
offset for a byte, a merge applied in the wrong order, a pre-tokenizer split that drops a character - still
produces plausible token ids.  `decode(encode(s)) == s` is the check that sees them, and it is exact because
the byte layer is lossless.  It is asserted over a corpus chosen to hit the boundaries: multi-byte UTF-8,
emoji (4-byte), combining marks, whitespace runs, and C0 control bytes.
"""
from __future__ import annotations

import bisect
import json
import pathlib
import sys
import threading

import regex

# ------------------------------------------------------------------ byte <-> unicode (GPT-2 byte-level BPE)
def bytes_to_unicode() -> dict[int, str]:
    """The GPT-2 byte encoder: 256 bytes -> 256 printable characters, reversibly.

    Bytes 33..126, 161..172 and 174..255 map to themselves; the remaining 68 (space, newline, the C0
    controls and the high range that would be invisible) are shifted into 256+n so that no byte is
    unprintable.  The shift is the whole trick and getting its ORDER wrong is invisible in the output ids.
    """
    bs = (list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


BYTE_TO_UNICODE = bytes_to_unicode()
UNICODE_TO_BYTE = {v: k for k, v in BYTE_TO_UNICODE.items()}

# The `qwen35` pre-tokenizer, transcribed from the ORACLE rather than from the family resemblance:
# `.ref/llama.cpp/src/llama-vocab.cpp` L396, `case LLAMA_VOCAB_PRE_TYPE_QWEN35`.  The commented-out line
# above it is the `tokenizer.json` original, and llama.cpp's active version differs from it - it spells the
# contraction classes out instead of using `(?i:...)`, which is behaviourally the same.
#
# THE `\p{M}` IS THE WHOLE POINT OF THIS BEING TRANSCRIBED.  The QWEN3 pattern two cases earlier (L389) is
# the same shape with `\p{L}` where this has `[\p{L}\p{M}]` and without `\p{M}` in the punctuation negation.
# Writing the QWEN3 pattern for `qwen35` looks right, round-trips perfectly, and is wrong: a combining mark
# is `\p{M}`, so without it the mark gets swallowed into the following punctuation run and a token like `_j`
# never forms.  It cost 3 strings out of 1875 and only `tokenize_oracle_check` could see it.
QWEN35_PATTERN = (
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


# The `deepseek-v3` pre-tokenizer (DeepSeek-V3 / V4.1; llama.cpp LLAMA_VOCAB_PRE_TYPE_DEEPSEEK3_LLM, the same regex list as
# JoyAI and Hunyuan-dense).  UNLIKE the single-pattern families it is a SEQUENCE: each pattern splits the pieces the
# one before it left (a span a pattern does not match stays a piece of its own), so digits (runs of 1..3) and CJK
# runs are cut out before the general word / punctuation / whitespace pattern sees the rest.
DEEPSEEK3_PATTERNS = (
    r"\p{N}{1,3}",
    "[一-龥぀-ゟ゠-ヿ]+",
    r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+"
    r"| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
)


# The `gemma4` pre-tokenizer (Gemma 4 26B-A4B), transcribed from third_party/strata-llama
# src/llama-vocab.cpp L528-537, `case LLAMA_VOCAB_PRE_TYPE_GEMMA4`:
#
#     // Gemma4 uses SPM-style BPE: spaces are replaced with ▁ by the
#     // normalizer, then BPE merges run on the whole text without
#     // word-level pre-splitting. We only need to split on newlines
#     // since BPE merge lookup asserts no newlines in tokens.
#     regex_exprs = { "[^\n]+|[\n]+" };
#     byte_encode = false; // uses raw UTF-8, not GPT-2 byte encoding
#
# SPLITTING is only on newlines.  The rest of the rule lives in _spm_encode and token_bytes: the
# space -> ▁ (U+2581) replacement happens BEFORE the split (escape_whitespaces, L2235 + L3501), the
# merges run on RAW UTF-8 (no GPT-2 byte alphabet), a piece that is all newlines is looked up in the
# vocabulary as a whole first (L637, PR #21343), and a merged piece outside the vocabulary falls back
# to the <0xXX> byte tokens (L717-733).
GEMMA4_PATTERN = r"[^\n]+|[\n]+"

# The end-of-generation text list of llama-vocab.cpp L2886-2909, verbatim: any token whose TEXT is in it
# gets LLAMA_TOKEN_ATTR_CONTROL OR-ed in whatever its GGUF type says, and the F-mode partition (L3256)
# skips CONTROL tokens.  Transcribed in full (not just the gemma4 entries) because the block is common
# code; for this vocabulary only `<|tool_response>` (type 4) changes behaviour - see Tokenizer.__init__.
_GEMMA4_EOG_TEXTS = frozenset((
    "<|eot_id|>", "<|im_end|>", "<|end|>", "<|return|>", "<|call|>", "<|flush|>", "<|calls|>",
    "<end_of_turn>", "<|endoftext|>", "</s>", "<|eom_id|>", "<EOT>", "_<EOT>", "[EOT]", "[EOS]",
    "<|end_of_text|>", "<end_of_utterance>", "<eos>", "<turn|>", "<|tool_response>",
    "<\uff5cend\u2581of\u2581sentence\uff5c>", "[e~[",
))


def _sequence_findall(patterns, text: str) -> list[str]:
    """llama.cpp's unicode_regex_split: the pieces of `text` after each pattern in turn splits every piece into its
    matches and the unmatched spans between them."""
    pieces = [text]
    for pat in patterns:
        nxt = []
        for piece in pieces:
            pos = 0
            for m in pat.finditer(piece):
                if m.start() > pos:
                    nxt.append(piece[pos:m.start()])
                nxt.append(m.group())
                pos = m.end()
            if pos < len(piece):
                nxt.append(piece[pos:])
        pieces = nxt
    return pieces


class UnknownPreTokenizer(ValueError):
    """The model names a pre-tokenizer type this file has no splitting rule for."""


def pre_tokenizer_kind(pre) -> str | None:
    """The splitting rule `pre` (the GGUF's tokenizer.ggml.pre, or a pack's tokenizer.json "pre") stands for: "qwen35", "deepseek3",
    "gemma4", or None for a type this file does not know.  An empty or missing value is the qwen35 default, as it always was.

    `qwen4` is the qwen35 rule: the Qwen4-35B-A3B preview's vocabulary and merge list are byte-identical to
    Qwen3.8-Flash-Next's (tools/qwen4_intake.py checks the sha256 of both), and a gpt2 BPE whose vocabulary and merges
    are the same tokenizes the same text only if its pre-tokenizer is the same one.  A different rule would show up as
    a chat prompt cut into pieces the template's own ids do not name, which the round-trip check reports.

    `gemma4` is the SPM-style rule (GEMMA4_PATTERN).  A gemma4 GGUF carries no tokenizer.ggml.pre at all;
    llama.cpp derives the type from the model name (llama-vocab.cpp L2110: `tokenizer_model == "gemma4"` sets
    `tokenizer_pre = "gemma4"`, L2232-2235 turns it into LLAMA_VOCAB_PRE_TYPE_GEMMA4 with escape_whitespaces),
    and from_gguf does the same derivation so a pack's "pre": "gemma4" is what the reader sees."""
    p = "qwen35" if pre is None or pre == "" else str(pre)
    if p in ("qwen35", "qwen4"):
        return "qwen35"
    if p == "gemma4":
        return "gemma4"
    if p.startswith("deepseek"):
        return "deepseek3"
    return None


class Tokenizer:
    def __init__(self, tokens: list[str], merges: list[str], token_types: list[int] | None = None,
                 pre: str = "qwen35", special_ids: dict[str, int] | None = None):
        self.tokens = tokens
        self.pre = pre
        if pre_tokenizer_kind(pre) is None:
            # Not a fallback: another model's pre-tokenizer splits text differently, so encoding with the qwen35 rule would
            # change every prompt without any error (llama.cpp has one rule per `tokenizer.ggml.pre` type for the same reason).
            raise UnknownPreTokenizer("This model splits text with a rule Strata doesn't have yet (%r), so it isn't loaded: "
                                      "running it with the wrong rule would change what it reads." % (pre,))
        # SPM-style BPE (gemma4): raw UTF-8, spaces as ▁, newline-only splitting - see GEMMA4_PATTERN.
        self.spm = pre_tokenizer_kind(pre) == "gemma4"
        self.token_types = token_types
        self.special_ids = special_ids or {}
        self.ids = {t: i for i, t in enumerate(tokens)}
        if len(self.ids) != len(tokens):
            raise ValueError("vocabulary has duplicate tokens: %d entries, %d unique"
                             % (len(tokens), len(self.ids)))
        # Merge rules as (left, right) -> rank.  A merge list that is not a total order over its pairs, or one
        # naming a token that is not in the vocabulary, would make BPE silently produce different ids than the
        # model was trained with, so both are checked here rather than discovered as a bad answer later.
        self.ranks: dict[tuple[str, str], int] = {}
        for i, m in enumerate(merges):
            parts = m.split(" ")
            if len(parts) != 2:
                raise ValueError("merge %d is not a pair: %r" % (i, m))
            if parts[0] not in self.ids or parts[1] not in self.ids:
                raise ValueError("merge %d names a token outside the vocabulary: %r" % (i, m))
            self.ranks[(parts[0], parts[1])] = i
        # The <0xXX> byte tokens of an SPM-style vocabulary (GGUF token type 6 = BYTE): the fallback
        # llama.cpp uses when a BPE result is not in the vocabulary (llama-vocab.cpp L717-733), one
        # per UTF-8 byte, and bytes with no token are dropped (there is no UNK).  byte -> id.
        self._byte_ids: dict[int, int] = {}
        if self.spm and token_types:
            for i, t in enumerate(tokens):
                b = self._byte_token_hex(t)
                if b is not None and i < len(token_types) and token_types[i] == 6:
                    self._byte_ids[b] = i
        if pre_tokenizer_kind(pre) == "deepseek3":
            seq = [regex.compile(x) for x in DEEPSEEK3_PATTERNS]
            self._split = lambda text: _sequence_findall(seq, text)
        elif self.spm:
            # gemma4: escape_whitespaces (llama-vocab.cpp L2235, applied per raw-text fragment at L3501)
            # turns every ' ' into ▁ BEFORE the split; the merges then run on raw UTF-8.  The all-newline
            # piece lookup (L637) needs the vocabulary, so it lives in _spm_encode, not here.
            self._re = regex.compile(GEMMA4_PATTERN)
            self._split = lambda text: self._re.findall(text.replace(" ", "\u2581"))
        else:
            self._re = regex.compile(QWEN35_PATTERN)
            self._split = self._re.findall

        # The literals matched directly instead of being run through BPE.  GGUF token types: 3 = CONTROL,
        # 4 = USER_DEFINED.  The two classes behave DIFFERENTLY and llama.cpp's own tokenizer settled which:
        #
        #   * type 4 (USER_DEFINED: `<think>`, `<tool_call>`, `<tool_response>`, ...) is matched ALWAYS,
        #     with or without parse_special.
        #   * type 3 (CONTROL: `<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, ...) is matched ONLY when
        #     parse_special is set.
        #
        # Measured, not assumed: with parse_special=False the oracle still emitted `<tool_response>` as one
        # token and mine emitted four, and the three disagreements were exactly the type-4 cases while every
        # type-3 case agreed.  Treating both classes alike costs 3 strings in 1229 and silently changes a chat
        # prompt, because `<|im_end|>` decomposed into ordinary pieces is not the token the model expects.
        self.special_tokens: dict[str, int] = {}
        if token_types:
            for i, ty in enumerate(token_types):
                if ty in (3, 4):
                    self.special_tokens[tokens[i]] = i
        if self.spm:
            # llama.cpp's end-of-generation text list (llama-vocab.cpp L2886-2909) ORs
            # LLAMA_TOKEN_ATTR_CONTROL into every token whose TEXT appears in it, whatever its GGUF type,
            # and the F-mode partition (L3256) skips CONTROL tokens.  So a type-4 token named there stops
            # being matched without parse_special even though the GGUF says USER_DEFINED.  For this
            # vocabulary that is exactly `<|tool_response>`; `<eos>` and `<turn|>` are already type 3 and
            # `</s>` is type 1, so the block changes nothing for them.  The gemma4/paddleocr workaround
            # (L2999-3027) then demotes `</s>` back to NORMAL when `<|tool_response>` is present - for a
            # type-1 `</s>` that is the state it started in, and for a hypothetical type-3/4 `</s>` it
            # must leave the special set entirely.  Measured: the oracle splits `<|tool_response>` with
            # parse_special=False while `<|tool_call>` still matches as one token.
            if "</s>" in self.special_tokens and "<|tool_response>" in self.special_tokens:
                self.special_tokens.pop("</s>", None)
        always_excluded = {t for t, i in self.special_tokens.items()
                           if self.spm and t in _GEMMA4_EOG_TEXTS and token_types and token_types[i] == 4}
        always = [t for t, i in self.special_tokens.items()
                  if token_types and token_types[i] == 4 and t not in always_excluded]
        self.control_tokens = [t for t, i in self.special_tokens.items() if token_types and token_types[i] == 3]
        # Longest literal first, or `<|im_end|>` could match a shorter prefix of itself.  `regex.escape` so a
        # token containing regex metacharacters (several do: `<|`, `[`, `(`) is matched literally.
        self._always_re = self._alt(always)
        self._special_re = self._alt(list(self.special_tokens))
        # Initialize once, rather than allocating a default dict and looking it up
        # through __dict__.setdefault on each encoded segment or decoded token.
        self._piece_ids: dict[str, list[int]] = {}
        self._bytes_cache: dict[int, bytes] = {}
        # How far a special-token match can look ahead of where it starts (PromptEncoder's margin).
        self.max_special_len = max((len(t) for t in self.special_tokens), default=1)

    @staticmethod
    def _alt(literals: list[str]):
        if not literals:
            return None
        return regex.compile("|".join(regex.escape(s) for s in sorted(literals, key=len, reverse=True)))

    @staticmethod
    def _byte_token_hex(t: str) -> int | None:
        """The byte a `<0xXX>` token stands for, or None when the text is not one - the check llama.cpp
        applies when it builds its byte map (llama-vocab.cpp L1390-1396: length 6, `<0x` prefix, `>`
        suffix, two hex digits)."""
        if len(t) == 6 and t[:3] == "<0x" and t[-1] == ">" and \
                all(c in "0123456789abcdefABCDEF" for c in t[3:5]):
            return int(t[3:5], 16)
        return None

    # -------------------------------------------------------------- constructors
    @classmethod
    def from_gguf(cls, path) -> "Tokenizer":
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
        from gguf_reader import GGUFFile
        md = GGUFFile(pathlib.Path(path)).metadata
        need = ["tokenizer.ggml.tokens", "tokenizer.ggml.merges"]
        missing = [k for k in need if k not in md]
        if missing:
            raise ValueError("GGUF is missing %s; it does not carry a tokenizer" % ", ".join(missing))
        model = md.get("tokenizer.ggml.model")
        if model not in ("gpt2", "gemma4"):
            raise ValueError("expected a byte-level BPE tokenizer (model 'gpt2' or 'gemma4'), got %r" % model)
        special = {k: int(md[k]) for k in md
                   if k.startswith("tokenizer.ggml.") and k.endswith("_token_id")}
        pre = md.get("tokenizer.ggml.pre")
        if model == "gemma4" and not pre:
            # a gemma4 GGUF carries no tokenizer.ggml.pre; llama.cpp derives the rule from the model
            # name (llama-vocab.cpp L2110: model "gemma4" -> tokenizer_pre = "gemma4"; L2232-2235:
            # pre "gemma4" -> LLAMA_VOCAB_PRE_TYPE_GEMMA4, escape_whitespaces = true)
            pre = "gemma4"
        return cls(list(md["tokenizer.ggml.tokens"]), list(md["tokenizer.ggml.merges"]),
                   list(md.get("tokenizer.ggml.token_type") or []) or None,
                   pre or "qwen35", special)

    @classmethod
    def from_sfarbic(cls, path) -> "Tokenizer":
        """The tokenizer straight out of a sfarbic file's TAG_TOKEN section (the blobs strata_tokenizer.extract
        writes, length-prefixed): no temp files, the section is read once and parsed in memory."""
        return tokenizer_from_files(_sfarbic_token_files(path))

    # -------------------------------------------------------------- the algorithm
    def _bpe(self, word: str) -> list[str]:
        """Merge `word` (already byte-mapped) by LOWEST RANK first, repeatedly - not left to right.

        Applying merges in list order rather than rank order is the classic BPE bug: it produces a different
        segmentation and a plausible token count.

        A word longer than HEAP_MIN symbols (a long CJK run, a minified blob: one pre-token piece of thousands of
        bytes) goes to _bpe_heap, which applies the same merges in the same order without rescanning every pair
        after each merge (#268: that rescan is O(n^2) and took seconds on an 8K-character CJK run).
        """
        if len(word) > self.HEAP_MIN:
            return self._bpe_heap(word)
        # `self` is read ONCE, here.  #1385: an interpreter (CPython 3.14.4) was seen handing this frame an int
        # for `self` partway through the scan (`'int' object has no attribute 'ranks'`).  Nothing in this class
        # can do that (no cache, decorator, slots or callback; a thread hammering test cannot make it happen),
        # so the scan below works on a local and no longer re-reads `self` once per symbol pair.
        ranks_get = self.ranks.get
        parts = list(word)
        while len(parts) > 1:
            best, best_rank = None, None
            for i in range(len(parts) - 1):
                r = ranks_get((parts[i], parts[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = i, r
            if best is None:
                break
            parts[best:best + 2] = [parts[best] + parts[best + 1]]
        return parts

    HEAP_MIN = 64       # words up to this many symbols keep the scan above, unchanged

    def _bpe_heap(self, word: str) -> list[str]:
        """_bpe's result in O(n log n): the symbols as a linked list, every adjacent pair with a rank in a heap
        keyed (rank, position).  Popping the lowest rank and then the lowest position is exactly the order the
        scan picks (its strict `<` keeps the leftmost of equal ranks), and a symbol's position is where it starts
        in the word, which only its left neighbour's merge can change - so a popped pair whose two symbols are
        no longer the ones it was pushed with is stale and skipped."""
        import heapq
        parts = list(word)
        n = len(parts)
        nxt = list(range(1, n)) + [-1]
        prv = list(range(-1, n - 1))
        ranks = self.ranks
        heap = []
        for i in range(n - 1):
            r = ranks.get((parts[i], parts[i + 1]))
            if r is not None:
                heap.append((r, i, parts[i], parts[i + 1]))
        heapq.heapify(heap)
        while heap:
            r, i, left, right = heapq.heappop(heap)
            j = nxt[i]
            if parts[i] != left or j < 0 or parts[j] != right:
                continue                                # stale: one of its symbols has merged since
            parts[i] = left + right
            parts[j] = None                             # j is gone: i takes its place in the list
            k = nxt[j]
            nxt[i] = k
            if k >= 0:
                prv[k] = i
                r2 = ranks.get((parts[i], parts[k]))
                if r2 is not None:
                    heapq.heappush(heap, (r2, i, parts[i], parts[k]))
            p = prv[i]
            if p >= 0:
                r2 = ranks.get((parts[p], parts[i]))
                if r2 is not None:
                    heapq.heappush(heap, (r2, p, parts[p], parts[i]))
        return [s for s in parts if s is not None]

    PIECE_CACHE_MAX = 200_000    # pre-tokenizer pieces remembered (an agent resends its whole history every turn)

    def _spm_encode(self, piece: str) -> list[int]:
        """One pre-tokenizer piece of an SPM-style (gemma4) vocabulary, the way llama.cpp's
        llm_tokenizer_bpe_session::tokenize does it (llama-vocab.cpp L619-739):

          * a piece that is all newlines and is a token of its own is that one token (L637, PR #21343 -
            the BPE merge lookup asserts no newlines in tokens, so the whole-piece lookup comes first);
          * otherwise the merges run on the piece's RAW UTF-8 - no GPT-2 byte alphabet, byte_encode=false
            (L536) - so _bpe works on the characters as they are;
          * a merged piece that is not in the vocabulary falls back to the `<0xXX>` byte tokens, one per
            UTF-8 byte, and bytes with no token are dropped, not replaced by UNK (L717-733)."""
        if piece.strip("\n") == "" and piece in self.ids:
            return [self.ids[piece]]
        out: list[int] = []
        for tok in self._bpe(piece):
            i = self.ids.get(tok)
            if i is None:
                for b in tok.encode("utf-8"):
                    j = self._byte_ids.get(b)
                    if j is not None:
                        out.append(j)
                continue
            out.append(i)
        return out

    def _encode_plain(self, text: str) -> list[int]:
        out: list[int] = []
        # A piece's ids depend on the piece alone, so repeated pieces (most of a resent conversation) are looked up
        # instead of merged again.  The ids are the ones _bpe gives: this only skips the work.
        cache = self._piece_ids
        for piece in self._split(text):
            got = cache.get(piece)
            if got is None:
                if self.spm:
                    got = self._spm_encode(piece)
                else:
                    mapped = "".join(BYTE_TO_UNICODE[b] for b in piece.encode("utf-8"))
                    got = []
                    for tok in self._bpe(mapped):
                        i = self.ids.get(tok)
                        if i is None:
                            raise KeyError("BPE produced a token outside the vocabulary: %r" % tok)
                        got.append(i)
                if len(cache) < self.PIECE_CACHE_MAX:
                    cache[piece] = got
            out.extend(got)
        return out

    def _encode_matching(self, text: str, pat, plain=(), marks: list | None = None) -> list[int]:
        """Encode `text`, emitting any literal `pat` matches as single tokens and BPE-ing the rest.

        The split happens on the RAW text, before the byte mapping, because a special token's string is a
        literal to match rather than bytes to decompose.  Everything between the matches is tokenized
        normally - which is why a near-miss like `<|im_star` still costs ordinary tokens.  A match that starts
        inside one of the `plain` (start, end) spans is left to the text around it (#537).

        `marks`, when given, receives (end of the match in `text`, ids so far) for every match: the points where
        the encoding of a longer text with the same beginning can resume (PromptEncoder).
        """
        if pat is None:
            return self._encode_plain(text)
        out: list[int] = []
        pos = 0
        # Matches arrive in text order. For reusable span sequences, consume each
        # span once instead of scanning the entire list for every literal match.
        # Sorting a copy handles unsorted/overlapping input without mutating it.
        # Other iterables keep the original consumption semantics below.
        span_sequence = isinstance(plain, (list, tuple)) and bool(plain)
        if span_sequence:
            spans = iter(sorted(plain))
            upcoming = next(spans, None)
            plain_end = 0
        for m in pat.finditer(text):
            start = m.start()
            if span_sequence:
                while upcoming is not None and upcoming[0] <= start:
                    plain_end = max(plain_end, upcoming[1])
                    upcoming = next(spans, None)
                if start < plain_end:
                    continue
            elif plain and any(a <= start < b for a, b in plain):
                continue
            if start > pos:
                out.extend(self._encode_plain(text[pos:start]))
            out.append(self.special_tokens[m.group(0)])
            pos = m.end()
            if marks is not None:
                marks.append((pos, len(out)))
        if pos < len(text):
            out.extend(self._encode_plain(text[pos:]))
        return out

    def encode(self, text: str, parse_special: bool = False, plain=()) -> list[int]:
        """Tokenize `text`.

        `parse_special` controls only the type-3 CONTROL literals such as `<|im_end|>`; the type-4
        USER_DEFINED ones such as `<think>` are matched either way.  See the note in `__init__`.
        `plain`: (start, end) spans of `text` that are ordinary text even where they spell a literal - a
        `</think>` quoted in a message (#537) - and are tokenized with the text around them.
        """
        return self._encode_matching(text, self._special_re if parse_special else self._always_re, plain)

    def encode_marked(self, text: str, parse_special: bool = False, plain=()) -> tuple[list[int], list[tuple[int, int]]]:
        """encode() and its resume points: (end offset in `text`, ids so far) after every special-token match."""
        marks: list[tuple[int, int]] = []
        return self._encode_matching(text, self._special_re if parse_special else self._always_re, plain, marks), marks

    def token_bytes(self, i: int) -> bytes:
        """The raw bytes of one token (a multi-byte character can be split across tokens)."""
        cache = self._bytes_cache
        b = cache.get(i)
        if b is None:
            if i < 0 or i >= len(self.tokens):
                raise IndexError("token id %d is outside the vocabulary (%d)" % (i, len(self.tokens)))
            if self.token_types and i < len(self.token_types) and self.token_types[i] in (3, 4):
                # a special token's string is the literal text (DeepSeek's `<｜User｜>`, `｜DSML｜` hold characters outside
                # the byte alphabet); for Qwen's ASCII specials it is the same bytes the alphabet would give
                b = cache[i] = self.tokens[i].encode("utf-8")
                return b
            if self.spm:
                # SPM-style (gemma4): the token text IS the UTF-8 (no byte alphabet to invert).  A <0xXX>
                # byte token (type 6) is the byte itself (llama-vocab.cpp L3729-3732); an ordinary token
                # carries ▁ (U+2581) for spaces and detokenize turns it back (L3720-3725,
                # llama_unescape_whitespace).  Note llama.cpp's public llama_detokenize ALSO applies
                # clean_up_tokenization_spaces (" ." -> ".", " 's" -> "'s", L3835); this decode is the
                # exact inverse of encode - the round trip the module is judged by - and does not.
                t = self.tokens[i]
                byte = self._byte_token_hex(t)
                if byte is not None and self.token_types and i < len(self.token_types) \
                        and self.token_types[i] == 6:
                    b = cache[i] = bytes([byte])
                else:
                    b = cache[i] = t.replace("\u2581", " ").encode("utf-8")
                return b
            raw = bytearray()
            for ch in self.tokens[i]:
                v = UNICODE_TO_BYTE.get(ch)
                if v is None:
                    raise KeyError("token %d contains a character outside the byte alphabet: %r" % (i, ch))
                raw.append(v)
            b = cache[i] = bytes(raw)
        return b

    def decode(self, ids: list[int], errors: str = "replace") -> str:
        return b"".join(self.token_bytes(i) for i in ids).decode("utf-8", errors=errors)


def tokenizer_from_files(files: dict) -> "Tokenizer":
    """The pack's tokenizer/ files - or the blobs of a sfarbic's TAG_TOKEN section - as one Tokenizer: the same
    objects tools/strata_tokenizer.extract writes (vocab.json maps token -> id; merges.txt is one "a b" per
    line, or a JSON list of them when tokenizer.json declares "merges_format": "json" - a gemma4 pack, whose
    merge list contains merges with newlines in their token texts that a line cannot carry)."""
    vocab = json.loads(files["vocab.json"].decode("utf-8"))          # {token: id}
    by_id = {int(i): t for t, i in vocab.items()}
    tokens = [by_id[i] for i in range(len(by_id))]
    cfg = json.loads(files["tokenizer.json"].decode("utf-8")) if "tokenizer.json" in files else {}
    raw = files["merges.txt"].decode("utf-8")
    merges = json.loads(raw) if cfg.get("merges_format") == "json" else raw.splitlines()
    token_types = json.loads(files["token_type.json"]) if "token_type.json" in files else None
    return Tokenizer(tokens, merges, token_types, cfg.get("pre", "qwen35"), cfg.get("special_ids") or {})


def _sfarbic_token_files(path) -> dict:
    """The tokenizer blobs straight out of a sfarbic file's TAG_TOKEN section (u32 name_len, name, u64 size,
    bytes, repeated): no temp files, the section is read once."""
    import struct
    with open(path, "rb") as f:
        head = f.read(4096)
        if head[:8] != b"SFARBIC\0":
            raise ValueError("%s is not a sfarbic file" % path)
        n_sections = struct.unpack_from("<I", head, 16)[0]
        tok = None
        for i in range(n_sections):
            tag, _r, off, size = struct.unpack_from("<IIQQ", head, 24 + 24 * i)
            if tag == 6:                                        # TAG_TOKEN
                tok = (off, size)
        if tok is None:
            raise ValueError("%s has no TAG_TOKEN section" % path)
        f.seek(tok[0])
        blob = f.read(tok[1])
    files, pos = {}, 0
    while pos < len(blob):
        (nlen,) = struct.unpack_from("<I", blob, pos)
        pos += 4
        name = blob[pos:pos + nlen].decode("utf-8")
        pos += nlen
        (size,) = struct.unpack_from("<Q", blob, pos)
        pos += 8
        files[name] = blob[pos:pos + size]
        pos += size
    return files


# ------------------------------------------------------------------ incremental prompts (#567)
def common_prefix_len(a: str, b: str) -> int:
    """Length of the longest common prefix, by slices (C speed) rather than a loop over characters."""
    n = min(len(a), len(b))
    lo, step = 0, 4096
    while lo < n:                                       # whole chunks first, doubling
        hi = min(n, lo + step)
        if a[lo:hi] != b[lo:hi]:
            break
        lo, step = hi, min(step * 2, 1 << 20)
    else:
        return n
    while hi - lo > 1:                                  # the first difference is in [lo, hi): bisect it
        mid = (lo + hi) // 2
        if a[lo:mid] == b[lo:mid]:
            lo = mid
        else:
            hi = mid
    return lo


def plain_agree_until(a, b, limit: int) -> int:
    """The first position below `limit` where the `plain` spans (#537) of two texts differ - a position inside a
    span in one and not in the other - or `limit`.  Spans are (start, end), sorted and disjoint."""
    def clip(spans):
        return [(x, min(y, limit)) for x, y in spans if x < limit and y > x]
    ca, cb = clip(a), clip(b)
    for (xa, ya), (xb, yb) in zip(ca, cb):
        if (xa, ya) != (xb, yb):
            return min(xa, xb) if xa != xb else min(ya, yb)
    if len(ca) != len(cb):
        return (ca if len(ca) > len(cb) else cb)[min(len(ca), len(cb))][0]
    return limit


class PromptEncoder:
    """`tok.encode(text, parse_special=True, plain=...)` for chat prompts, reusing the ids of an earlier prompt.

    A chat client sends the whole conversation every turn, and the rendered prompt of turn n+1 starts with most of
    turn n's.  Running BPE over all of it again costs hundreds of milliseconds at 100K tokens, even when the engine
    reuses the whole prefix.  So the ids up to a SPECIAL-TOKEN BOUNDARY both prompts share are taken as they were,
    and only the rest is encoded.

    WHY THAT IS EXACT.  Encoding splits the text at special-token matches and BPE-encodes each stretch between two
    matches on its own (`_encode_matching`): nothing crosses a match.  Whether a match is taken at position q
    depends only on text[q : q + max_special_len] and on whether q lies inside a `plain` span (#537: a </think>
    quoted in a message is text).  So if the two texts agree up to L and their plain spans agree below L, every
    decision the scan makes at a position before c = the end of some match, with c + max_special_len - 1 <= L, is
    the same for both - the same matches, the same stretches, the same ids up to c - and from c the scan starts
    afresh, exactly as it does on text[c:] with the spans shifted by c.  Hence encode(new) == ids_old[:ids at c] +
    encode(new[c:]).  The margin matters only for a vocabulary where a literal overlaps another's end; it costs
    re-encoding one short stretch.

    A few recent prompts are kept (one per conversation: a prompt replaces the one it continues, that is, one whose
    text it reuses for more than half; a prompt that shares only the template's head with every entry is a new
    entry), so a second client does not evict the first.  `encode(..., store=False)` reads the kept prompts without
    writing one (a token count is not a conversation's turn).  The tokenizer needs `encode_marked` and
    `max_special_len`.
    """

    def __init__(self, tok, keep: int = 4):
        self.tok, self.keep = tok, keep
        # (text, plain spans, ids, mark ends, mark counts)
        self.entries: list[tuple[str, tuple, list[int], list[int], list[int]]] = []
        self.lock = threading.Lock()
        self.last_reused = 0                            # characters taken from an earlier prompt (for tests)

    def encode(self, text: str, plain=(), store: bool = True) -> list[int]:
        plain = tuple(sorted(plain))
        with self.lock:
            entries = self.entries                      # replaced, never changed in place
        margin = self.tok.max_special_len - 1
        src, cut_k = None, -1
        for e in entries:
            same = plain_agree_until(e[1], plain, common_prefix_len(e[0], text))
            k = bisect.bisect_right(e[3], same - margin) - 1   # the last boundary c with c <= same - margin
            if k >= 0 and (src is None or e[3][k] > src[3][cut_k]):
                src, cut_k = e, k
        if src is None:
            ids, marks = self.tok.encode_marked(text, parse_special=True, plain=plain)
            ends, counts = [m[0] for m in marks], [m[1] for m in marks]
            self.last_reused = 0
        else:
            c, n = src[3][cut_k], src[4][cut_k]
            rest = tuple((max(x - c, 0), y - c) for x, y in plain if y > c)
            tail, marks = self.tok.encode_marked(text[c:], parse_special=True, plain=rest)
            ids = src[2][:n] + tail
            ends = src[3][:cut_k + 1] + [c + m[0] for m in marks]
            counts = src[4][:cut_k + 1] + [n + m[1] for m in marks]
            self.last_reused = c
        if not store:
            return ids
        # every rendered prompt starts with the template's header, so sharing a special boundary does not make two
        # prompts one conversation: only the entry whose text is mostly reused is replaced
        old = src if src is not None and 2 * src[3][cut_k] > len(src[0]) else None
        with self.lock:
            self.entries = [(text, plain, ids, ends, counts)] + [e for e in self.entries if e is not old][:self.keep - 1]
        return list(ids)

    def forget(self, ids: list[int]) -> None:
        """The prompt with these ids was refused: it is not kept."""
        with self.lock:
            self.entries = [e for e in self.entries if e[2] != ids]


# ------------------------------------------------------------------ the pack's tokenizer/ directory
def extract(gguf_path, out_dir) -> dict:
    """Write the tokenizer into `<out_dir>/tokenizer/` so the engine never opens the weight shards for it."""
    out = pathlib.Path(out_dir) / "tokenizer"
    out.mkdir(parents=True, exist_ok=True)
    tk = Tokenizer.from_gguf(gguf_path)
    cfg = {
        "model": "gemma4" if tk.spm else "gpt2",
        "pre": tk.pre,
        "vocab_size": len(tk.tokens),
        "n_merges": len(tk.ranks),
        "special_ids": tk.special_ids,
        "add_bos_token": False,
        # The pattern is SHIPPED, not recomputed by the reader: it is transcribed from llama.cpp for the
        # declared `pre` type, and a C++ port that re-derived it would be free to get `\p{M}` wrong again.
        "pre_pattern": GEMMA4_PATTERN if tk.spm else QWEN35_PATTERN,
        "pre_pattern_source": ("third_party/strata-llama src/llama-vocab.cpp L528-537 "
                               "(LLAMA_VOCAB_PRE_TYPE_GEMMA4, byte_encode=false)" if tk.spm else
                               ".ref/llama.cpp src/llama-vocab.cpp L396 (LLAMA_VOCAB_PRE_TYPE_QWEN35)"),
    }
    if tk.spm:
        cfg["merges_format"] = "json"    # merges.txt is a JSON list here, not one "a b" per line (see below)
    (out / "vocab.json").write_text(json.dumps(tk.ids, ensure_ascii=False), encoding="utf-8")
    merges_lines = ["%s %s" % k for k, _ in sorted(tk.ranks.items(), key=lambda kv: kv[1])]
    if tk.spm:
        # gemma4's merge list carries 465 merges whose token texts contain newlines (newline runs of 31 and
        # more: "\n"*31 + " " + "\n", which BPE fires on runs longer than the longest newline token), so
        # one-merge-per-line cannot carry them: a split on "\n" shreds those entries.  JSON strings escape
        # the newline, so the list round-trips exactly; tokenizer.json declares the format and
        # tokenizer_from_files reads it back.  A qwen pack is untouched (no newlines in its merges).
        (out / "merges.txt").write_text(json.dumps(merges_lines, ensure_ascii=False), encoding="utf-8")
    else:
        (out / "merges.txt").write_text("\n".join(merges_lines), encoding="utf-8")
    (out / "token_type.json").write_text(json.dumps(tk.token_types), encoding="utf-8")
    (out / "tokenizer.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    # the model's own chat template: fine-tunes change it (Swift 1.5 differs from Qwen3.8-Flash-Next's)
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from gguf_reader import GGUFFile
    tpl = GGUFFile(pathlib.Path(gguf_path)).metadata.get("tokenizer.chat_template")
    if tpl:
        (out / "chat_template.jinja").write_text(tpl, encoding="utf-8", newline="\n")
    return cfg


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", action="store_true", help="round-trip a corpus and report")
    args = ap.parse_args()
    cfg = extract(args.gguf, args.out)
    print("tokenizer/: vocab %d, merges %d, pre %s, specials %s"
          % (cfg["vocab_size"], cfg["n_merges"], cfg["pre"], cfg["special_ids"]))
    if args.check:
        tk = Tokenizer.from_gguf(args.gguf)
        corpus = ["", "Hello, world!", "  leading and trailing  ", "a\n\n\nb",
                  "def f(x):\n\treturn x  # comment\n", "\u4f60\u597d\uff0c\u4e16\u754c", "\u0645\u0631\u062d\u0628\u0627",
                  "\U0001f600\U0001f680\U0001f1fa\U0001f1f8", "e\u0301\u0301 combining", "\x00\x01\x7f control",
                  "\u00a0non-breaking\u00a0space", "1234567890", "MixedCASE_and-dashes", "\r\n\r\n", "\u2028\u2029",
                  "x" * 5000]
        bad = 0
        for s in corpus:
            ids = tk.encode(s)
            back = tk.decode(ids)
            if back != s:
                print("  *** ROUND TRIP FAILED *** %r -> %d ids -> %r" % (s[:40], len(ids), back[:40]))
                bad += 1
        print("round trip: %d strings, %d failed" % (len(corpus), bad))
        return 0 if bad == 0 else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
