"""The user-facing tokenizer."""
from __future__ import annotations

import json
import sys
import time
from typing import Iterable, List, Optional, Sequence, Tuple, Union

from . import _core
from . import pretokenize as pretok
from .corpus import Data, load_documents, sample_documents

FORMAT = "prunedbpe"
FORMAT_VERSION = 1


class Tokenizer:
    """A trained byte-level tokenizer.

    Ids 0-255 are the raw bytes; ids 256.. are the learned tokens in creation order.
    ``encode`` reproduces exactly what training did to the training corpus.
    """

    _CACHE_LIMIT = 1 << 20  # pretokenized pieces whose encoding is cached

    def __init__(self, ops: Sequence[Sequence[int]], meta: Optional[dict] = None,
                 pretokenize: Optional[str] = None):
        self._encoder = _core.Encoder([tuple(op) for op in ops])
        self.meta = dict(meta or {})
        self.pretokenize = pretokenize  # regex (or a name from pretokenize.PATTERNS), None = off
        self._pattern = pretok.compile_pattern(pretokenize) if pretokenize else None
        self._native = pretok.is_native(pretokenize)  # GPT-2 pattern: split in C++
        self._cache: dict = {}

    # ------------------------------------------------------------------ training
    @classmethod
    def train(
        cls,
        data: Data,
        vocab_size: int,
        *,
        recycle: bool = True,
        pretokenize: Optional[str] = None,
        gaps: bool = False,
        gap_after: float = 0.0,
        gap_scale: float = 1.0,
        gap_freeze_weight: float = 1.0,
        refine: bool = False,
        refine_trials: int = 0,
        overshoot: float = 1.0,
        space_prefix: Union[bool, str] = "word",
        ban_start: bytes = b"",
        ban_end: bytes = b"",
        min_count: int = 2,
        min_recycle_gain: int = 1,
        max_ops: Optional[int] = None,
        max_bytes: Optional[int] = None,
        chunk_bytes: int = 1 << 16,
        seed: int = 0,
        threads: int = 0,
        verbose: bool = False,
        progress_every: int = 200,
        _return_trainer: bool = False,
    ):
        """Learn a vocabulary of ``vocab_size`` tokens (including the 256 bytes).

        data:             path(s), text/bytes, or an iterable of those (one document each).
        recycle:          allow deleting tokens to reuse their slot (PrunedBPE); False = plain BPE.
        pretokenize:      "gpt2" (or a regex): split text into words first; tokens never cross
                          word boundaries. Trains on unique words weighted by count: much faster.
        refine:           after training, improve the vocabulary under the shortest parse (replace
                          rarely used tokens by frequent adjacent pairs of the shortest
                          segmentation; csrc/refine.h). The tokenizer then encodes with the
                          shortest parse by default. Not with gaps or pretokenize.
        overshoot:        with refine: train this many times the learned tokens first, then remove
                          the ones that are cheapest to lose under the shortest parse until
                          vocab_size is reached, then refine (1.0 = off).
        refine_trials:    refine further by trial: once no replace is predicted to gain, apply
                          the best candidate anyway and undo it unless the encoding got shorter,
                          until this many have failed in a row. Slow for what it finds (about
                          +0.1 points of bytes/token for 4x the refinement time at 32).
        space_prefix:     where the space between words goes. "word" (default): no token may end
                          in a space that follows a word (letter, digit, _, non-ASCII): the
                          space belongs to the next word (" word", never "word "), while
                          ", " and newline + indentation stay allowed. Tokens still cross
                          words (" of the"). Greedy merging alone always picks "word "; on
                          prose this rule ends 2-3% shorter, on code about 1% longer.
                          True: no token ends in a space at all, except a run of spaces
                          (the same on prose, 4-6% longer on code). False: no rule.
        gaps:             also allow gap actions: 1-gap template tokens like "(_)" (experimental).
                          Encodings are then in Polish (prefix) notation: a template id is
                          followed by the tokens of the unit in its hole.
        gap_freeze_weight: weight of the freeze cost / unlock gain in the estimated cost of gap
                          actions (docs/framework.md): a gap is charged for the merges its frozen
                          hole content can no longer make, deleting a template is credited for
                          the merges it releases. 1 = one token per merge (default). 0 = off:
                          gaps are then scored with only their immediate gain, which is wrong
                          and makes compression much worse; for comparison only.
        gap_after:        legacy hand-set cost term, for comparison: gap actions cost infinity
                          until this fraction of the vocab is used. Superseded by the freeze cost.
        gap_scale:        legacy hand-set factor on the immediate gain of gap actions.
        min_count:        every learned token covers at least this many occurrences when created.
        min_recycle_gain: minimum length reduction for a recycle; larger values stop training sooner.
        max_ops:          cap on the number of merge/delete ops.
        max_bytes:        train on a random sample of this many bytes (chunks of chunk_bytes).
        threads:          threads for pretokenization (0 = $PRUNEDBPE_THREADS, else the cores this
                          process may use, at most 16). Training itself is sequential.
        """
        if gaps and pretokenize:
            raise ValueError("gaps=True needs tokens across word boundaries; don't combine with pretokenize")
        if overshoot != 1.0 and (overshoot < 1.0 or not refine):
            raise ValueError("overshoot must be >= 1 and needs refine=True")
        train_vocab = 256 + int(round((vocab_size - 256) * overshoot))
        if refine and (gaps or pretokenize):
            raise ValueError("refine=True needs a merge-only vocabulary without pretokenization")
        docs = sample_documents(load_documents(data), max_bytes, chunk_bytes, seed)
        n_bytes = sum(len(d) for d in docs)
        t0 = time.perf_counter()
        weights = []
        if pretokenize and pretok.is_native(pretokenize):
            docs, weights = _core.gpt2_count(docs, threads)
        elif pretokenize:
            counts = pretok.count_pieces(docs, pretok.compile_pattern(pretokenize))
            docs, weights = list(counts.keys()), list(counts.values())
        if space_prefix not in (False, True, "word"):
            raise ValueError('space_prefix must be False, True or "word"')
        sp_mode = 2 if space_prefix == "word" else int(space_prefix)
        trainer = _core.Trainer(docs, weights, gaps=gaps, space_prefix=sp_mode, ban_start=ban_start,
                                ban_end=ban_end)
        t_init = time.perf_counter() - t0
        if verbose:
            what = f"{len(docs)} unique words" if pretokenize else f"{len(docs)} docs"
            print(f"[prunedbpe] {n_bytes / 2**20:.1f} MiB, {what}, indexed in {t_init:.1f}s", file=sys.stderr)

        n_ops = 0

        def progress(op, length, live):
            nonlocal n_ops
            n_ops += progress_every
            print(f"\r[prunedbpe] ops {n_ops:7d}  vocab {live:6d}  bytes/token {n_bytes / max(length, 1):6.3f}",
                  end="", file=sys.stderr, flush=True)

        trainer.train(
            train_vocab,
            recycle=recycle,
            min_pair_count=min_count,
            min_recycle_gain=min_recycle_gain,
            max_ops=-1 if max_ops is None else max_ops,
            gap_after=int(gap_after * vocab_size),
            gap_scale=gap_scale,
            gap_freeze_weight=gap_freeze_weight,
            callback=progress if verbose else None,
            callback_every=progress_every,
        )
        t_train = time.perf_counter() - t0 - t_init
        ops = trainer.ops()
        train_tokens, refined = trainer.length, None
        if refine:
            refiner = _core.Refiner(docs, ops)
            if train_vocab > vocab_size:
                refiner.prune(vocab_size, threads=threads)
            refiner.run(min_pair_count=min_count, min_gain=min_recycle_gain, threads=threads,
                        trials=refine_trials, space_prefix=sp_mode,
                        ban_start=ban_start, ban_end=ban_end)
            ops, train_tokens, refined = refiner.ops(), refiner.length, refiner.stats()
            refined["seconds"] = round(time.perf_counter() - t0 - t_init - t_train, 3)
            if verbose:
                print(f"[prunedbpe] refined under the shortest parse: {refined['replaces']} replaces, "
                      f"{refined['length_before']} -> {refined['length_after']} tokens "
                      f"in {refined['seconds']:.1f}s", file=sys.stderr)
            t_train += refined["seconds"]
        if verbose:
            print(f"\n[prunedbpe] {len(ops)} ops in {t_train:.1f}s, final vocab {trainer.live_tokens}, "
                  f"bytes/token {n_bytes / max(trainer.length, 1):.3f}", file=sys.stderr)
        meta = dict(
            vocab_size=vocab_size, recycle=recycle, pretokenize=pretokenize, space_prefix=space_prefix, gaps=gaps, gap_after=gap_after, gap_scale=gap_scale,
            gap_freeze_weight=gap_freeze_weight, min_count=min_count, min_recycle_gain=min_recycle_gain,
            max_ops=max_ops, max_bytes=max_bytes, chunk_bytes=chunk_bytes, seed=seed,
            train_bytes=n_bytes, train_tokens=train_tokens, train_seconds=round(t_train + t_init, 3),
        )
        if refine:
            # train_tokens is the length of the shortest parse; encode() uses that parse by default
            meta.update(refine=True, parse="shortest", refine_stats=refined)
        tok = cls(ops, meta, pretokenize=pretokenize)
        return (tok, trainer) if _return_trainer else tok

    # ------------------------------------------------------------------ encoding
    def encode(self, data: Union[str, bytes], shortest: Optional[bool] = None) -> List[int]:
        """Token ids of ``data``.

        shortest=False: replay the training operations on the text (the parse training used).
        shortest=True:  the fewest tokens of the final vocabulary that cover the text. Depends on
                        the vocabulary only; never longer than the replay, typically 2-4% shorter.
                        Not available with gap tokens or pretokenization.
        Default (None): the shortest parse if the tokenizer was trained with refine=True,
                        otherwise the replay.
        """
        if shortest is None:
            shortest = self.meta.get("parse") == "shortest"
        if shortest:
            self._check_shortest()
            return self._encoder.encode_shortest(data)
        if self._pattern is None:
            return self._encoder.encode(data)
        if self._native:
            return self._encoder.encode_pretokenized(data)
        if isinstance(data, str):
            data = data.encode("utf-8")
        pieces = pretok.split(data, self._pattern)
        cache = self._cache
        misses = list({p for p in pieces if p not in cache})
        if misses:
            if len(cache) + len(misses) > self._CACHE_LIMIT:
                cache.clear()
            for p, ids in zip(misses, self._encoder.encode_batch(misses, 0 if len(misses) > 2000 else 1)):
                cache[p] = ids
        out: List[int] = []
        for p in pieces:
            out.extend(cache[p])
        return out

    def _check_shortest(self) -> None:
        if self._pattern is not None or self.meta.get("gaps") or any(self._encoder.arities()):
            raise ValueError("shortest=True needs a merge-only vocabulary without pretokenization")

    def encode_batch(self, data: Iterable[Union[str, bytes]], threads: int = 0,
                     shortest: Optional[bool] = None) -> List[List[int]]:
        if shortest is None:
            shortest = self.meta.get("parse") == "shortest"
        if shortest:
            self._check_shortest()
            return self._encoder.encode_batch_shortest(list(data), threads)
        if self._native:
            return self._encoder.encode_batch_pretokenized(list(data), threads)
        if self._pattern is not None:
            return [self.encode(d) for d in data]
        return self._encoder.encode_batch(list(data), threads)

    def decode_bytes(self, ids: Sequence[int]) -> bytes:
        return self._encoder.decode(list(ids))

    def decode(self, ids: Sequence[int], errors: str = "replace") -> str:
        return self.decode_bytes(ids).decode("utf-8", errors=errors)

    # ------------------------------------------------------------------ vocabulary
    @property
    def vocab_size(self) -> int:
        return self._encoder.vocab_size

    def vocab(self) -> List[Union[bytes, Tuple[bytes, bytes]]]:
        """Every id's bytes; for a template token the pair (before hole, after hole)."""
        out = []
        for b, pre, ar in zip(self._encoder.vocab(), self._encoder.prefixes(), self._encoder.arities()):
            out.append((pre, b[len(pre):]) if ar else b)
        return out

    def is_template(self, i: int) -> bool:
        return bool(self._encoder.arities()[i])

    def show(self, i: int, hole: str = "␣") -> str:
        """Readable form of a token, templates with `hole` marking the gap."""
        v = self.vocab()[i]
        if isinstance(v, tuple):
            return v[0].decode("utf-8", "replace") + hole + v[1].decode("utf-8", "replace")
        return v.decode("utf-8", "replace")

    @property
    def ops(self) -> List[tuple]:
        """Training history: (kind, a, b, z) with kind 0 = merge (a, b) -> z, 1 = delete a,
        2 = gap merge (a _ b) -> z.
        Ids here are internal (never reused); see docs/algorithm.md."""
        return self._encoder.ops()

    # ------------------------------------------------------------------ persistence
    def to_dict(self) -> dict:
        ops = []
        for kind, a, b, _z in self.ops:
            ops.append([a, b] if kind == _core.MERGE else [a, b, "gap"] if kind == _core.GAP else [a])
        return {"format": FORMAT, "version": FORMAT_VERSION, "meta": self.meta,
                "pretokenize": pretok.PATTERNS.get(self.pretokenize, self.pretokenize), "ops": ops}

    @classmethod
    def from_dict(cls, d: dict) -> "Tokenizer":
        if d.get("format") != FORMAT or d.get("version") != FORMAT_VERSION:
            raise ValueError(f"not a {FORMAT} v{FORMAT_VERSION} file")
        ops, z = [], 256
        for op in d["ops"]:
            if len(op) == 2:
                ops.append((_core.MERGE, op[0], op[1], z))
                z += 1
            elif len(op) == 3 and op[2] == "gap":
                ops.append((_core.GAP, op[0], op[1], z))
                z += 1
            elif len(op) == 1:
                ops.append((_core.DELETE, op[0], -1, -1))
            else:
                raise ValueError(f"bad op {op!r}")
        return cls(ops, d.get("meta"), pretokenize=d.get("pretokenize"))

    def save(self, path) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, separators=(",", ":"))

    @classmethod
    def load(cls, path) -> "Tokenizer":
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def __getstate__(self):
        return self.to_dict()

    def __setstate__(self, state):
        other = Tokenizer.from_dict(state)
        self.__dict__.update(other.__dict__)

    def __repr__(self) -> str:
        return f"Tokenizer(vocab_size={self.vocab_size}, ops={len(self.ops)})"
