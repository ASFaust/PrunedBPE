"""Optional word-level pretokenization.

The GPT-2 pattern runs in C++ (exact reimplementation, csrc/pretokenize.cpp, multithreaded);
the Python implementation here is the reference and handles custom patterns.

Text is split into pieces (words with their leading space, numbers, punctuation runs,
whitespace) and tokens never cross piece boundaries. Training then only needs the unique
pieces with their counts, which is much smaller than the corpus.

Bytes that are not valid UTF-8 are kept through ``surrogateescape``, and the pattern ends in a
catch-all branch, so splitting is lossless for arbitrary bytes.
"""
from __future__ import annotations

import codecs
import re
from collections import Counter
from typing import Dict, Iterable, List

# GPT-2 style; `_` is punctuation (as in GPT-2), so identifiers split at underscores.
GPT2 = r"""'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+|[\s\S]"""

PATTERNS: Dict[str, str] = {"gpt2": GPT2}


def is_native(name_or_regex) -> bool:
    """True if the pattern is the GPT-2 one, which has an exact C++ implementation."""
    return bool(name_or_regex) and PATTERNS.get(name_or_regex, name_or_regex) == GPT2


def compile_pattern(name_or_regex: str) -> "re.Pattern[str]":
    return re.compile(PATTERNS.get(name_or_regex, name_or_regex))


def split(data: bytes, pattern: "re.Pattern[str]") -> List[bytes]:
    text = data.decode("utf-8", "surrogateescape")
    pieces = [p.encode("utf-8", "surrogateescape") for p in pattern.findall(text)]
    if sum(len(p) for p in pieces) != len(data):
        raise ValueError("pretokenizer pattern does not cover the whole input (add a catch-all branch)")
    return pieces


def iter_pieces(data: bytes, pattern: "re.Pattern[str]", chunk_bytes: int = 1 << 22,
                margin: int = 1 << 12) -> Iterable[List[str]]:
    """Yield the pieces of ``data`` in batches, decoding and scanning chunk by chunk.

    Only pieces that end at least ``margin`` characters before the end of the decoded buffer are
    accepted; the rest is carried into the next round. A match depends only on the text up to
    one character past its end, so accepted pieces are exactly those of a full scan. A piece
    longer than the margin (e.g. a huge whitespace run) is simply carried until the buffer
    covers it.
    """
    dec = codecs.getincrementaldecoder("utf-8")("surrogateescape")
    buf = ""
    n = len(data)
    for i in range(0, max(n, 1), chunk_bytes):
        final = i + chunk_bytes >= n
        buf += dec.decode(data[i:i + chunk_bytes], final=final)
        if final:
            yield pattern.findall(buf)
            return
        limit = len(buf) - margin
        batch, last = [], 0
        for m in pattern.finditer(buf):
            if m.end() > limit:
                break
            batch.append(m.group())
            last = m.end()
        yield batch
        buf = buf[last:]


def count_pieces(docs: Iterable[bytes], pattern: "re.Pattern[str]", chunk_bytes: int = 1 << 22,
                 margin: int = 1 << 12) -> Counter:
    """Count pieces over all documents with memory bounded by ``chunk_bytes``."""
    counts: Counter = Counter()
    total = 0
    for d in docs:
        total += len(d)
        for batch in iter_pieces(d, pattern, chunk_bytes, margin):
            counts.update(batch)
    out: Counter = Counter()
    for piece, c in counts.items():
        out[piece.encode("utf-8", "surrogateescape")] += c
    if sum(len(p) * c for p, c in out.items()) != total:
        raise ValueError("pretokenizer pattern does not cover the whole input (add a catch-all branch)")
    return out
