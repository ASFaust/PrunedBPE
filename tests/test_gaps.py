import random

import pytest

from prunedbpe import Tokenizer, _core
from test_core import random_docs

G, M = _core.GAP, _core.MERGE


@pytest.mark.parametrize("seed", range(16))
def test_gap_state_consistent_and_replay_exact(seed):
    docs = random_docs(seed, alphabet=b"(ab)" if seed % 2 else b"ab c")
    t = _core.Trainer(docs, gaps=True)
    t.verify()
    t.train(330, recycle=False, callback=lambda *a: t.verify())
    assert any(op[0] == G for op in t.ops())
    enc = _core.Encoder(t.ops())
    for d, s in zip(docs, t.sequences()):
        assert enc.encode_internal(d) == s
        assert enc.decode(enc.encode(d)) == d


def test_gap_merge_semantics():
    # "(x)" three times with different x: one gap token, each occurrence becomes [G, x]
    t = _core.Trainer([b"(a)(b)(c)"], gaps=True)
    assert t.gap_count(ord("("), ord(")")) == 3
    g = t.gap_merge(ord("("), ord(")"))
    assert t.sequences() == [[g, ord("a"), g, ord("b"), g, ord("c")]]
    assert t.arity(g) == 1
    t.verify()
    # a pair merge with a template keeps the hole: "f(x)" -> F(x)
    t2 = _core.Trainer([b"f(a)f(b)"], gaps=True)
    g = t2.gap_merge(ord("("), ord(")"))
    f = t2.merge(ord("f"), g)
    assert t2.sequences() == [[f, ord("a"), f, ord("b")]]
    assert t2.arity(f) == 1
    t2.verify()


def test_gap_overlaps_resolve_left_to_right():
    # a a b b: skip-pairs (a,_,b) at 0 and 1 overlap; only the first applies
    t = _core.Trainer([b"aabb"], gaps=True)
    assert t.gap_count(ord("a"), ord("b")) == 2
    g = t.gap_merge(ord("a"), ord("b"))
    assert t.sequences() == [[g, ord("a"), ord("b")]]
    t.verify()
    enc = _core.Encoder(t.ops())
    assert enc.encode_internal(b"aabb") == t.sequences()[0]


def test_nested_templates_decode():
    # one gap op collapses all nesting levels: ((a)) -> G(G(a)) -> [G, G, a]
    ops = [(G, ord("("), ord(")"), 256)]
    enc = _core.Encoder(ops)
    for text in [b"((a))", b"(((x)))", b"(a)(b)", b"((a)b)", b"(", b")(", b"()"]:
        ids = enc.encode(text)
        assert enc.decode(ids) == text, (text, ids)
    assert enc.encode(b"((a))") == [256, 256, ord("a")]
    assert enc.encode(b"(((x)))") == [256, 256, 256, ord("x")]
    t = _core.Trainer([b"((a))((b))"], gaps=True)
    g = t.gap_merge(ord("("), ord(")"))
    assert t.sequences() == [[g, g, ord("a"), g, g, ord("b")]]
    t.verify()
    with pytest.raises(RuntimeError):
        _core.Encoder([(G, ord("a"), ord("b"), 256), (M, 256, 256, 257)])  # two holes


def test_template_cannot_double_hole():
    t = _core.Trainer([b"(a)(b)(c)(d)"], gaps=True)
    g = t.gap_merge(ord("("), ord(")"))
    assert t.pair_count(g, g) == 0  # G(a) G(b) would need two holes
    with pytest.raises(RuntimeError):
        t.merge(g, g)


def test_tokenizer_api_with_gaps(tmp_path):
    code = "".join(f"print(x{i})\nfoo[y{i % 7}] = bar(z{i % 5})\n" for i in range(300))
    tok = Tokenizer.train(code, 300, recycle=False, gaps=True)
    templates = [tok.show(i) for i in range(tok.vocab_size) if tok.is_template(i)]
    assert templates, "expected some template tokens"
    for s in [code, "print(foo)", "((((", "x]"]:
        assert tok.decode(tok.encode(s)) == s
    tok.save(tmp_path / "t.json")
    tok2 = Tokenizer.load(tmp_path / "t.json")
    assert tok2.encode(code) == tok.encode(code)
    assert tok2.vocab() == tok.vocab()


# ---------------------------------------------------------------- gaps + recycling
D = _core.DELETE


@pytest.mark.parametrize("seed", range(16))
def test_gaps_with_recycling_consistent(seed):
    docs = random_docs(seed, alphabet=b"(ab)" if seed % 2 else b"ab c")
    t = _core.Trainer(docs, gaps=True)
    t.train(320, recycle=True, callback=lambda *a: t.verify())
    enc = _core.Encoder(t.ops())
    for d, s in zip(docs, t.sequences()):
        assert enc.encode_internal(d) == s
    # unseen input exercises the unfold rule
    rng = random.Random(seed)
    for _ in range(30):
        x = bytes(rng.choice(b"(ab) c") for _ in range(rng.randint(0, 120)))
        assert enc.decode(enc.encode(x)) == x


def test_gap_tokens_get_recycled():
    deleted_gaps = 0
    for seed in range(16):
        docs = random_docs(seed, alphabet=b"(ab)" if seed % 2 else b"ab c")
        t = _core.Trainer(docs, gaps=True)
        t.train(300, recycle=True)
        deleted_gaps += sum(op[0] == D and t.arity(op[1]) == 1 for op in t.ops())
    assert deleted_gaps > 0


def test_deleting_template_releases_hole_content():
    # (a) -> G(a); deleting G gives back ( a ) with a top-level again
    ops = [(G, ord("("), ord(")"), 256), (D, 256, -1, -1), (M, ord("("), ord("a"), 257)]
    enc = _core.Encoder(ops)
    assert enc.encode_internal(b"(a)") == [257, ord(")")]
    t = _core.Trainer([b"(a)(a)(b)"], gaps=True)
    g = t.gap_merge(ord("("), ord(")"))
    t.remove_token(g)
    t.verify()
    assert t.sequences() == [list(b"(a)(a)(b)")]
    assert t.pair_count(ord("("), ord("a")) == 2  # unfrozen: can merge again


def test_unfold_when_deleting_inside_a_hole():
    # ab -> X, ( _ ) -> G; "(ab)" becomes G(X). Deleting X while it sits in the hole
    # must unfold G first: ( a b ).
    ops = [(M, ord("a"), ord("b"), 256), (G, ord("("), ord(")"), 257), (D, 256, -1, -1)]
    enc = _core.Encoder(ops)
    assert enc.encode_internal(b"(ab)") == [ord("("), ord("a"), ord("b"), ord(")")]
    assert enc.encode_internal(b"((ab))") == list(b"((ab))")
    assert enc.encode_internal(b"(x)(ab)") == [257, ord("x"), ord("("), ord("a"), ord("b"), ord(")")]
    for x in [b"(ab)", b"((ab))", b"(x)(ab)", b"ab(ab)ab"]:
        assert enc.decode(enc.encode(x)) == x
    # training refuses to delete a token that sits in a hole
    t = _core.Trainer([b"(ab)(ab)"], gaps=True)
    x = t.merge(ord("a"), ord("b"))
    t.gap_merge(ord("("), ord(")"))
    with pytest.raises(RuntimeError):
        t.remove_token(x)


@pytest.mark.parametrize("seed", range(12))
def test_freeze_weight_consistent(seed):
    rng = random.Random(seed)
    alpha = rng.choice([b"(ab)", b"([x]) ,", b"\"a b\""])
    docs = random_docs(seed, n_docs=rng.randint(1, 5), alphabet=alpha, max_len=500)
    t = _core.Trainer(docs, gaps=True)
    t.train(300, recycle=bool(seed % 2), gap_freeze_weight=rng.choice([0.5, 1.0, 2.0]),
            gap_sample=rng.choice([4, 256]), callback=lambda *a: t.verify())
    enc = _core.Encoder(t.ops())
    for d, s in zip(docs, t.sequences()):
        assert enc.encode_internal(d) == s
        assert enc.decode(enc.encode(d)) == d


def test_freeze_weight_rescues_early_gaps():
    # Templates around frequent words: unpenalized gaps freeze the words in holes early.
    rng = random.Random(1)
    words = [b"alpha", b"beta", b"gamma", b"delta", b"omega"]
    text = b" ".join(b"(" + rng.choice(words) + b")" for _ in range(3000))
    sizes = {}
    for fw in (0.0, 1.0):
        tok = Tokenizer.train(text, 300, gaps=True, gap_after=0.0, gap_freeze_weight=fw)
        sizes[fw] = len(tok.encode(text))
    assert sizes[1.0] <= sizes[0.0]
