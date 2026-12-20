import pickle
import random

import pytest

from prunedbpe import Tokenizer, _core


def random_docs(seed, n_docs=6, alphabet=b"ab c", max_len=300):
    rng = random.Random(seed)
    docs = []
    for _ in range(n_docs):
        n = rng.randint(0, max_len)
        # mix of random symbols and repeated chunks, so that runs and long repeats occur
        out = bytearray()
        while len(out) < n:
            if rng.random() < 0.3 and out:
                s = rng.randrange(len(out))
                out += out[s:s + rng.randint(1, 20)]
            else:
                out += bytes([rng.choice(alphabet)]) * rng.choice([1, 1, 1, 2, 3, 7])
        docs.append(bytes(out[:n]))
    return docs


# ---------------------------------------------------------------- reference plain BPE
def ref_count(seqs, weights):
    counts = {}
    for seq, w in zip(seqs, weights):
        i = 0
        while i < len(seq) - 1:
            a, b = seq[i], seq[i + 1]
            if a == b:  # run: floor(L/2) non-overlapping pairs
                j = i
                while j < len(seq) and seq[j] == a:
                    j += 1
                if (j - i) // 2:
                    counts[(a, a)] = counts.get((a, a), 0) + w * ((j - i) // 2)
                i = j - 1
                continue
            counts[(a, b)] = counts.get((a, b), 0) + w
            i += 1
    return counts


def ref_merge(seq, a, b, z):
    out, i = [], 0
    while i < len(seq):
        if i + 1 < len(seq) and seq[i] == a and seq[i + 1] == b:
            out.append(z)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out


def ref_bpe(docs, weights, vocab_size, min_count):
    seqs = [list(d) for d in docs]
    ops, z = [], 256
    while z < vocab_size:
        counts = ref_count(seqs, weights)
        if not counts:
            break
        # the C++ heap breaks ties by the larger (a, b) key
        (a, b), c = max(counts.items(), key=lambda kv: (kv[1], kv[0]))
        if c < min_count:
            break
        seqs = [ref_merge(s, a, b, z) for s in seqs]
        ops.append((0, a, b, z))
        z += 1
    return ops, seqs


@pytest.mark.parametrize("seed", range(8))
def test_plain_bpe_matches_reference(seed):
    docs = random_docs(seed)
    weights = [random.Random(seed).randint(1, 3) for _ in docs]
    t = _core.Trainer(docs, weights)
    t.train(300, recycle=False)
    ops, seqs = ref_bpe(docs, weights, 300, 2)
    assert t.ops() == ops
    assert t.sequences() == seqs


# ---------------------------------------------------------------- incremental state
@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("recycle", [False, True])
def test_state_consistent_after_every_op(seed, recycle):
    docs = random_docs(seed, alphabet=b"abcd " if seed % 2 else b"ab")
    t = _core.Trainer(docs)
    t.train(290, recycle=recycle, callback=lambda *a: t.verify())
    t.verify()
    if recycle:
        assert any(op[0] == _core.DELETE for op in t.ops()) or seed % 2 == 0


@pytest.mark.parametrize("seed", range(12))
def test_merges_respect_min_count(seed):
    docs = random_docs(seed)
    t = _core.Trainer(docs)
    t.train(400, min_pair_count=3)
    lengths = [sum(map(len, docs))] + t.lengths()
    for i, op in enumerate(t.ops()):
        if op[0] == _core.MERGE:
            assert lengths[i] - lengths[i + 1] >= 3


def test_vocab_budget_and_length_monotone():
    docs = random_docs(3, n_docs=20, max_len=2000, alphabet=b"abcdefgh ")
    t = _core.Trainer(docs)
    t.train(320)
    assert t.live_tokens <= 320
    lengths = t.lengths()
    live = t.live_counts()
    # recycles never make the encoding longer; full-vocab phase only recycles
    for i in range(1, len(lengths)):
        if live[i] == live[i - 1] + 1:
            assert lengths[i] < lengths[i - 1]


# ---------------------------------------------------------------- encoder
@pytest.mark.parametrize("seed", range(12))
def test_encoder_replays_training(seed):
    docs = random_docs(seed, alphabet=b"abcd " if seed % 2 else b"ab")
    t = _core.Trainer(docs)
    t.train(300)
    enc = _core.Encoder(t.ops())
    for d, s in zip(docs, t.sequences()):
        assert enc.encode_internal(d) == s


@pytest.mark.parametrize("seed", range(6))
def test_roundtrip_unseen_bytes(seed):
    docs = random_docs(seed, alphabet=b"abcd ")
    tok = Tokenizer.train(docs, 300)
    rng = random.Random(seed)
    for _ in range(20):
        x = bytes(rng.choice(b"abcd \x00\xff") for _ in range(rng.randint(0, 200)))
        ids = tok.encode(x)
        assert tok.decode_bytes(ids) == x
        assert all(0 <= i < tok.vocab_size for i in ids)


def test_text_api_and_persistence(tmp_path):
    text = "the theme of the thesis: then there were these three trees. " * 50
    tok = Tokenizer.train([text, "naïve café ünïcödé " * 20], 300, min_count=2)
    ids = tok.encode("the café")
    assert tok.decode(ids) == "the café"
    assert tok.encode_batch(["the", "café", ""]) == [tok.encode("the"), tok.encode("café"), []]

    path = tmp_path / "tok.json"
    tok.save(path)
    tok2 = Tokenizer.load(path)
    assert tok2.vocab() == tok.vocab()
    assert tok2.encode(text) == tok.encode(text)
    tok3 = pickle.loads(pickle.dumps(tok))
    assert tok3.encode(text) == tok.encode(text)
    assert tok3.meta == tok.meta


def test_train_from_files_and_sampling(tmp_path):
    p = tmp_path / "a.txt"
    p.write_bytes(b"hello world " * 1000)
    tok = Tokenizer.train(str(p), 280, max_bytes=5000, chunk_bytes=1000)
    assert tok.meta["train_bytes"] == 5000
    assert tok.decode_bytes(tok.encode(b"hello world")) == b"hello world"


def test_invalid_op_log_rejected():
    with pytest.raises(RuntimeError):
        _core.Encoder([(0, 97, 98, 300)])  # ids must be consecutive from 256
    with pytest.raises(RuntimeError):
        _core.Encoder([(1, 97, -1, -1)])  # bytes cannot be deleted


# ---------------------------------------------------------------- pretokenization
def test_pretokenize_lossless_and_no_cross_word_tokens(tmp_path):
    import os
    text = ("def __init__(self, x):\n        return self.value[x]  # it's 2026\n" * 40
            + "naïve café, über alles. " * 30)
    tok = Tokenizer.train(text, 400, pretokenize="gpt2")
    rng = random.Random(0)
    for s in [text, "it's", "", " " * 9, os.urandom(500), b"\xff\xfe__x__"]:
        assert tok.decode_bytes(tok.encode(s)) == (s.encode() if isinstance(s, str) else s)
    from prunedbpe import pretokenize as pretok
    pieces = set(pretok.split(text.encode(), pretok.compile_pattern("gpt2")))
    for v in tok.vocab()[256:]:
        assert any(v in p for p in pieces), v  # never spans a word boundary
    # trained on weighted unique words: encoding the corpus gives the trainer's length
    assert len(tok.encode(text)) == tok.meta["train_tokens"]
    tok.save(tmp_path / "p.json")
    tok2 = Tokenizer.load(tmp_path / "p.json")
    assert tok2.encode(text) == tok.encode(text)
    assert pickle.loads(pickle.dumps(tok)).encode(text) == tok.encode(text)
    with pytest.raises(ValueError):
        Tokenizer.train(text, 300, pretokenize="gpt2", gaps=True, recycle=False)


def test_chunked_piece_counts_match_unchunked():
    from collections import Counter

    from prunedbpe import pretokenize as pretok
    pat = pretok.compile_pattern("gpt2")
    rng = random.Random(1)
    parts = ["foo", "  bar", "\n", "\n\n", "   \n", "x\ny", "it's", " __a__", "\t", "1234", "é", " " * 30]
    for _ in range(20):
        d = "".join(rng.choice(parts) for _ in range(400)).encode()
        ref = Counter(pretok.split(d, pat))
        for cs in (1, 7, 50, 1000):
            for margin in (1, 2, 5, 4096):
                assert pretok.count_pieces([d], pat, chunk_bytes=cs, margin=margin) == ref


def test_native_gpt2_split_matches_python_regex():
    from prunedbpe import pretokenize as pretok
    pat = pretok.compile_pattern("gpt2")
    atoms = ["a", "é", "日本", "x_y", "__", "1", "٣", "½", "'s", "'re", "'ll", "'S", "'", " ", "  ", "\n",
             "\r\n", "\u00a0", "\u3000", ".", "(", "😀", "\u0301", " 's", " 'x"]
    bad = [b"\xff", b"\xc0\xaf", b"\xe2\x82", b"\xed\xa0\x80", b"\xf4\x90\x80\x80", b"\x80", b"\xf0\x9f\x98"]
    rng = random.Random(0)
    for _ in range(3000):
        d = b"".join(rng.choice(bad) if rng.random() < 0.1 else rng.choice(atoms).encode()
                     for _ in range(rng.randint(0, 25)))
        assert _core.gpt2_split(d) == pretok.split(d, pat), d
        # counting cuts documents into regions; tiny regions put cuts everywhere possible
        ref = pretok.count_pieces([d, d[: len(d) // 2]], pat)
        for region in (1, 5):
            p, c = _core.gpt2_count([d, d[: len(d) // 2]], 3, region)
            assert dict(zip(p, c)) == ref


def test_native_and_python_pretokenization_agree():
    text = ("def __init__(self, x):\n        return self.value[x]  # it's 2026\n" * 40
            + "naïve café, über alles. " * 30)
    from prunedbpe.pretokenize import GPT2
    a = Tokenizer.train(text, 400, pretokenize="gpt2")
    b = Tokenizer.train(text, 400, pretokenize=GPT2 + "|(?!)")  # same pattern, forces the Python path
    assert a.ops == b.ops
    assert a.encode(text) == b.encode(text)
    assert a.encode_batch([text, "x"]) == [a.encode(text), a.encode("x")]


def test_viz_pieces_cover_text():
    from prunedbpe import viz
    text = "f(a[i], (b + c)) wörld\n" * 30
    for gaps in (False, True):
        tok = Tokenizer.train(text, 320, gaps=gaps, gap_after=0.0)
        data, pieces = viz.token_pieces(tok, text)
        covered = sorted(s for p in pieces for s in p.spans)
        assert covered[0][0] == 0 and covered[-1][1] == len(data)
        assert all(a[1] == b[0] for a, b in zip(covered, covered[1:]))  # disjoint, no holes
        for layout in (viz.svg_rows, viz.svg_matrix):
            assert layout(tok, text.splitlines()[0]).startswith("<svg")


def test_default_threads_is_capped(monkeypatch):
    """threads=0 must never mean "every core of the machine" (shared servers)."""
    import os
    from prunedbpe import _core
    monkeypatch.delenv("PRUNEDBPE_THREADS", raising=False)
    n = _core.default_threads()
    assert 1 <= n <= 16
    if hasattr(os, "sched_getaffinity"):
        assert n <= len(os.sched_getaffinity(0))
    monkeypatch.setenv("PRUNEDBPE_THREADS", "3")
    assert _core.default_threads() == 3
    monkeypatch.setenv("PRUNEDBPE_THREADS", "junk")
    assert _core.default_threads() == n


def _shortest_reference(data, vocab):
    """Fewest tokens covering data, by a plain dynamic program."""
    words = set(vocab)
    longest = max(map(len, words))
    best = [0] + [len(data) + 1] * len(data)
    for i in range(len(data)):
        for j in range(i + 1, min(len(data), i + longest) + 1):
            if data[i:j] in words and best[i] + 1 < best[j]:
                best[j] = best[i] + 1
    return best[-1]


@pytest.mark.parametrize("recycle", [False, True])
def test_shortest_segmentation(recycle):
    import random
    from prunedbpe import Tokenizer
    rng = random.Random(3)
    words = ["ab", "abc", "bcd", "cdab", "a", "dd", "abcdabcd", "\u00e9t\u00e9"]
    text = " ".join(rng.choice(words) for _ in range(3000)).encode()
    tok = Tokenizer.train([text[:12000]], 256 + 60, recycle=recycle)
    for data in (text[12000:], b"", b"x", bytes(range(256)) * 2, text[:50]):
        ids = tok.encode(data, shortest=True)
        assert tok.decode_bytes(ids) == data
        assert len(ids) == _shortest_reference(data, tok.vocab())
        assert len(ids) <= len(tok.encode(data))
    batch = [text[i:i + 500] for i in range(0, 5000, 500)]
    assert tok.encode_batch(batch, threads=2, shortest=True) == [tok.encode(b, shortest=True) for b in batch]
    assert tok.encode("ab abc", shortest=True) == tok.encode(b"ab abc", shortest=True)


def test_shortest_needs_merge_only_vocab():
    from prunedbpe import Tokenizer
    text = b"f(a) g(b) h(c) f(b) g(c) h(a) " * 200
    with pytest.raises(ValueError):
        Tokenizer.train([text], 300, gaps=True).encode(text, shortest=True)
    with pytest.raises(ValueError):
        Tokenizer.train([text], 300, pretokenize="gpt2").encode(text, shortest=True)


@pytest.mark.parametrize("seed,trials,exact,exact_add", [
    (0, 0, False, 0), (1, 0, False, 0), (2, 0, True, 0), (0, 25, False, 0), (1, 25, True, 0), (2, 25, True, 0),
    (3, 0, True, 0), (0, 0, True, 8), (1, 0, True, 8), (2, 5, True, 4)])
def test_refine_keeps_an_exact_shortest_parse(seed, trials, exact, exact_add):
    """The refiner's locally updated parse, counts and length equal a parse from scratch, every
    replace shortens the training encoding, and the encoder reproduces its length."""
    rng = random.Random(seed)
    syl = ["ka", "to", "mi", "ren", "sol", "ta", "ve", "lo", "qu", "ist", "an", "der", "en", "sch"]
    words = ["".join(rng.choice(syl) for _ in range(rng.randrange(1, 4))) for _ in range(150)]
    zipf = [1 / (i + 1) for i in range(len(words))]
    docs = [" ".join(rng.choices(words, zipf, k=rng.randrange(50, 900))).encode() for _ in range(12)]
    base = Tokenizer.train(docs, 256 + 250, space_prefix=False)   # the Refiner below runs without the rule
    ref = _core.Refiner(docs, base.ops)
    lengths = []
    accepted = lambda: ref.stats()["replaces"] + ref.stats()["trial_replaces"]
    for _ in range(400):                       # one replace at a time, verified after each
        before = accepted()
        ref.run(max_replaces=before + 1, threads=2, trials=trials, exact_removal=exact, exact_add=exact_add)
        if accepted() == before:
            break
        assert ref.verify()
        lengths.append(ref.length)
    assert ref.verify()
    st = ref.stats()
    assert len(lengths) >= 5, "the test corpus should allow some replaces"
    assert lengths == sorted(lengths, reverse=True) and len(set(lengths)) == len(lengths)
    assert st["length_before"] - st["length_after"] >= st["replaces"] + st["trial_gain"]
    if not exact and not exact_add:            # cover bound: guaranteed gains
        assert st["length_before"] - st["length_after"] >= st["bound_gain"] + st["trial_gain"]
        assert st["shortfalls"] == 0
    assert st["bound_gain"] >= st["replaces"] and st["trial_gain"] >= st["trial_replaces"]
    assert (st["add_evals"] > 0) == (exact_add > 0)
    if trials:                                 # undone trials leave no trace (verified above)
        assert st["trial_fails"] >= trials
    else:
        assert st["trial_fails"] == st["trial_replaces"] == 0
    tok = Tokenizer(ref.ops())
    assert tok.vocab_size == base.vocab_size
    assert sum(len(tok.encode(d, shortest=True)) for d in docs) == ref.length
    assert ref.length <= sum(len(base.encode(d, shortest=True)) for d in docs)


def test_train_with_refine():
    rng = random.Random(5)
    syl = ["ka", "to", "mi", "ren", "sol", "ta", "ve", "lo", "qu", "ist", "an", "der", "en", "sch"]
    words = ["".join(rng.choice(syl) for _ in range(rng.randrange(1, 4))) for _ in range(150)]
    text = " ".join(rng.choices(words, [1 / (i + 1) for i in range(len(words))], k=8000)).encode()
    base = Tokenizer.train([text], 256 + 250)
    tok = Tokenizer.train([text], 256 + 250, refine=True)
    assert tok.meta["refine_stats"]["replaces"] >= 5
    assert tok.meta["parse"] == "shortest" and tok.vocab_size == base.vocab_size
    ids = tok.encode(text)                     # shortest parse by default
    assert tok.decode_bytes(ids) == text
    assert len(ids) == tok.meta["train_tokens"] < len(base.encode(text, shortest=True))
    assert tok.encode(text, shortest=False) != ids or len(ids) == len(tok.encode(text, shortest=False))
    again = pickle.loads(pickle.dumps(tok))
    assert again.encode(text) == ids and again.encode_batch([text[:500]]) == [tok.encode(text[:500])]
    with pytest.raises(ValueError):
        Tokenizer.train([text], 300, refine=True, gaps=True)


@pytest.mark.parametrize("kw", [dict(recycle=False), dict(recycle=True), dict(recycle=True, refine=True),
                                dict(recycle=True, gaps=True)])
def test_space_prefix(kw):
    """With space_prefix no token ends in a space, except runs of spaces."""
    rng = random.Random(7)
    syl = ["ka", "to", "mi", "ren", "sol", "ta", "ve", "lo", "qu", "ist", "an", "der", "en", "sch"]
    words = ["".join(rng.choice(syl) for _ in range(rng.randrange(1, 4))) for _ in range(150)]
    zipf = [1 / (i + 1) for i in range(len(words))]
    lines = ["    " * rng.randrange(1, 4) + " ".join(rng.choices(words, zipf, k=8)) for _ in range(800)]
    text = "\n".join(lines).encode()                  # indented lines: runs of spaces before any word
    tok, trainer = Tokenizer.train([text], 256 + 250, space_prefix=True, _return_trainer=True, **kw)
    trainer.verify()
    whole = [v if isinstance(v, bytes) else v[0] + v[1] for v in tok.vocab()]
    bad = [v for v in whole[256:] if v.endswith(b" ") and v.strip(b" ")]
    assert not bad, bad[:5]
    assert any(v.startswith(b" ") and v.strip(b" ") for v in whole)        # " word" tokens exist
    assert any(len(v) > 1 and not v.strip(b" ") for v in whole)              # runs of spaces allowed
    assert tok.decode_bytes(tok.encode(text)) == text
    wtok = Tokenizer.train([text.replace(b" ", b", ", 2000)], 256 + 250, space_prefix="word", **kw)
    wv = [v if isinstance(v, bytes) else v[0] + v[1] for v in wtok.vocab()][256:]
    assert not [v for v in wv if v.endswith(b" ") and v.rstrip(b" ")[-1:].isalnum()]
    assert any(v.endswith(b", ") for v in wv)                               # allowed after punctuation
    free = Tokenizer.train([text], 256 + 250, **kw)
    assert any(v.endswith(b" ") and v.strip(b" ") for v in
               [v if isinstance(v, bytes) else v[0] + v[1] for v in free.vocab()][256:])


def test_edge_bans():
    """ban_start / ban_end: no longer token starts / ends with the byte, except runs of it."""
    rng = random.Random(3)
    words = ["".join(rng.choice("abcdest") for _ in range(rng.randrange(2, 6))) for _ in range(80)]
    text = " ".join(rng.choices(words, [1 / (i + 1) for i in range(80)], k=5000)).encode()
    for kw in (dict(recycle=False), dict(recycle=True, refine=True)):
        tok = Tokenizer.train([text], 256 + 200, ban_end=b" s", ban_start=b"t", **kw)
        long = [v for v in tok.vocab()[256:] if len(set(v)) > 1]
        assert long and not [v for v in long if v[-1:] in (b" ", b"s") or v[:1] == b"t"]
        assert tok.decode_bytes(tok.encode(text)) == text
    strict = Tokenizer.train([text], 256 + 200, space_prefix=True, recycle=False)
    same = Tokenizer.train([text], 256 + 200, ban_end=b" ", recycle=False)
    assert strict.vocab() == same.vocab()


def test_prune_under_the_shortest_parse():
    """overshoot: train larger, prune the cheapest tokens; the parse stays exact, the size is met."""
    rng = random.Random(5)
    syl = ["ka", "to", "mi", "ren", "sol", "ta", "ve", "lo", "qu", "ist", "an", "der", "en", "sch"]
    words = ["".join(rng.choice(syl) for _ in range(rng.randrange(1, 4))) for _ in range(150)]
    zipf = [1 / (i + 1) for i in range(len(words))]
    docs = [" ".join(rng.choices(words, zipf, k=rng.randrange(50, 900))).encode() for _ in range(12)]
    big = Tokenizer.train(docs, 256 + 400, space_prefix=False)
    ref = _core.Refiner(docs, big.ops)
    for target in (256 + 380, 256 + 300, 256 + 250):
        before = ref.length
        ref.prune(target, threads=2)
        assert ref.verify() and ref.live == target and ref.length >= before
    st = ref.stats()
    assert st["pruned"] == 150 and st["length_after"] - st["length_before"] == st["prune_cost"]
    tok = Tokenizer(ref.ops())
    assert sum(1 for v in tok.vocab() if v) == 256 + 250
    assert sum(len(tok.encode(d, shortest=True)) for d in docs) == ref.length
    tok2 = Tokenizer.train(docs, 256 + 250, refine=True, overshoot=1.6)
    assert sum(1 for v in tok2.vocab() if v) == 256 + 250
    assert all(tok2.decode_bytes(tok2.encode(d)) == d for d in docs)
    with pytest.raises(ValueError):
        Tokenizer.train(docs, 256 + 250, overshoot=1.5)
