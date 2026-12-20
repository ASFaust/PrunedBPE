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
    with pytest.raises(ValueError):
        Tokenizer.train(code, 300, gaps=True)  # recycle defaults to True
