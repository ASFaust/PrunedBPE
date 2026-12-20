"""The user-facing tokenizer."""
from __future__ import annotations

import json
import sys
import time
from typing import Iterable, List, Optional, Sequence, Tuple, Union

from . import _core
from .corpus import Data, load_documents, sample_documents

FORMAT = "prunedbpe"
FORMAT_VERSION = 1


class Tokenizer:
    """A trained byte-level tokenizer.

    Ids 0-255 are the raw bytes; ids 256.. are the learned tokens in creation order.
    ``encode`` reproduces exactly what training did to the training corpus.
    """

    def __init__(self, ops: Sequence[Sequence[int]], meta: Optional[dict] = None):
        self._encoder = _core.Encoder([tuple(op) for op in ops])
        self.meta = dict(meta or {})

    # ------------------------------------------------------------------ training
    @classmethod
    def train(
        cls,
        data: Data,
        vocab_size: int,
        *,
        recycle: bool = True,
        gaps: bool = False,
        gap_after: float = 0.9,
        gap_scale: float = 1.0,
        min_count: int = 2,
        min_recycle_gain: int = 1,
        max_ops: Optional[int] = None,
        max_bytes: Optional[int] = None,
        chunk_bytes: int = 1 << 16,
        seed: int = 0,
        verbose: bool = False,
        progress_every: int = 200,
        _return_trainer: bool = False,
    ):
        """Learn a vocabulary of ``vocab_size`` tokens (including the 256 bytes).

        data:             path(s), text/bytes, or an iterable of those (one document each).
        recycle:          allow deleting tokens to reuse their slot (PrunedBPE); False = plain BPE.
        gaps:             also learn 1-gap template tokens like "(_)" (experimental; needs recycle=False).
                          Encodings are then trees in prefix order: a template id is followed by
                          the tokens of the unit in its hole.
        gap_after:        gap merges compete only once the vocab is this full (fraction). A gap freezes
                          the unit in its hole, so gaps over single bytes early on hurt badly.
        gap_scale:        gap counts are multiplied by this when competing with pair merges.
        min_count:        every learned token covers at least this many occurrences when created.
        min_recycle_gain: minimum length reduction for a recycle; larger values stop training sooner.
        max_ops:          cap on the number of merge/delete ops.
        max_bytes:        train on a random sample of this many bytes (chunks of chunk_bytes).
        """
        if gaps and recycle:
            raise ValueError("gaps=True cannot be combined with recycling yet; pass recycle=False")
        docs = sample_documents(load_documents(data), max_bytes, chunk_bytes, seed)
        n_bytes = sum(len(d) for d in docs)
        t0 = time.perf_counter()
        trainer = _core.Trainer(docs, gaps=gaps)
        t_init = time.perf_counter() - t0
        if verbose:
            print(f"[prunedbpe] {n_bytes / 2**20:.1f} MiB in {len(docs)} docs, indexed in {t_init:.1f}s",
                  file=sys.stderr)

        n_ops = 0

        def progress(op, length, live):
            nonlocal n_ops
            n_ops += progress_every
            print(f"\r[prunedbpe] ops {n_ops:7d}  vocab {live:6d}  bytes/token {n_bytes / max(length, 1):6.3f}",
                  end="", file=sys.stderr, flush=True)

        trainer.train(
            vocab_size,
            recycle=recycle,
            min_pair_count=min_count,
            min_recycle_gain=min_recycle_gain,
            max_ops=-1 if max_ops is None else max_ops,
            gap_after=int(gap_after * vocab_size),
            gap_scale=gap_scale,
            callback=progress if verbose else None,
            callback_every=progress_every,
        )
        t_train = time.perf_counter() - t0 - t_init
        ops = trainer.ops()
        if verbose:
            print(f"\n[prunedbpe] {len(ops)} ops in {t_train:.1f}s, final vocab {trainer.live_tokens}, "
                  f"bytes/token {n_bytes / max(trainer.length, 1):.3f}", file=sys.stderr)
        meta = dict(
            vocab_size=vocab_size, recycle=recycle, gaps=gaps, gap_after=gap_after, gap_scale=gap_scale, min_count=min_count, min_recycle_gain=min_recycle_gain,
            max_ops=max_ops, max_bytes=max_bytes, chunk_bytes=chunk_bytes, seed=seed,
            train_bytes=n_bytes, train_tokens=trainer.length, train_seconds=round(t_train, 3),
        )
        tok = cls(ops, meta)
        return (tok, trainer) if _return_trainer else tok

    # ------------------------------------------------------------------ encoding
    def encode(self, data: Union[str, bytes]) -> List[int]:
        return self._encoder.encode(data)

    def encode_batch(self, data: Iterable[Union[str, bytes]], threads: int = 0) -> List[List[int]]:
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
        return {"format": FORMAT, "version": FORMAT_VERSION, "meta": self.meta, "ops": ops}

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
        return cls(ops, d.get("meta"))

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
        self._encoder, self.meta = other._encoder, other.meta

    def __repr__(self) -> str:
        return f"Tokenizer(vocab_size={self.vocab_size}, ops={len(self.ops)})"
