"""Turning user input into a list of byte documents, with optional random sampling."""
from __future__ import annotations

import os
import random
from typing import Iterable, List, Optional, Union

Data = Union[str, bytes, os.PathLike, Iterable[Union[str, bytes, os.PathLike]]]


def _as_bytes(x) -> bytes:
    if isinstance(x, bytes):
        return x
    if isinstance(x, str):
        return x.encode("utf-8")
    raise TypeError(f"expected str or bytes, got {type(x).__name__}")


def load_documents(data: Data) -> List[bytes]:
    """Accepts a path, raw text/bytes, or an iterable of those.

    A ``str`` is treated as a path if such a file exists, otherwise as text. Use ``bytes``
    or a list of strings to be unambiguous.
    """
    if isinstance(data, (str, bytes, os.PathLike)):
        data = [data]
    docs = []
    for item in data:
        if isinstance(item, os.PathLike) or (isinstance(item, str) and len(item) < 4096 and os.path.isfile(item)):
            with open(item, "rb") as f:
                docs.append(f.read())
        else:
            docs.append(_as_bytes(item))
    return docs


def sample_documents(docs: List[bytes], max_bytes: Optional[int], chunk_bytes: int = 1 << 16,
                     seed: int = 0) -> List[bytes]:
    """Random subset of at most ``max_bytes``: documents are cut into chunks of
    ``chunk_bytes`` and chunks are drawn without replacement. Pairs never span chunks."""
    total = sum(len(d) for d in docs)
    if max_bytes is None or total <= max_bytes:
        return docs
    chunks = [(i, s) for i, d in enumerate(docs) for s in range(0, len(d), chunk_bytes)]
    random.Random(seed).shuffle(chunks)
    out, size = [], 0
    for i, s in chunks:
        if size >= max_bytes:
            break
        piece = docs[i][s:s + min(chunk_bytes, max_bytes - size)]
        out.append(piece)
        size += len(piece)
    return out
