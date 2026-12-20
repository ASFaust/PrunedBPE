"""Calibration: vocabularies from other trainers, scored with the same shortest-parse encoder.

SentencePiece (BPE and unigram), trained without splitting on whitespace so pieces may cross
words like ours, against plain / recycling / recycling + refinement. Every vocabulary gets the
same budget (256 bytes + vocab - 256 learned tokens) and is scored on held-out text with the
shortest segmentation (bytes/token, higher = better). For SentencePiece its own encoder
(Viterbi by piece probability) is reported as well.

SentencePiece reads lines and cannot hold a newline or tab in a piece, so both are mapped to
private-use characters for training and mapped back in the pieces; texts are fed in chunks of
at most 4000 bytes. Its single-byte pieces duplicate our byte tokens and are not counted
against its budget.

    MEM=32G CPUS=4 bench/run_limited.sh python bench/calibrate.py --corpus prose --seed 1
"""
import argparse
import io
import json
import os
import time
from pathlib import Path

import sentencepiece as spm

from prunedbpe import Tokenizer, _core
from prunedbpe.corpus import sample_documents

DATA = Path(__file__).resolve().parent.parent / "data"
NL, TAB = "\ue000", "\ue001"


def to_sp(text: str) -> str:
    return text.replace("\n", NL).replace("\t", TAB)


def from_sp(piece: str) -> bytes:
    return piece.replace("\u2581", " ").replace(NL, "\n").replace(TAB, "\t").encode("utf-8")


def chunks(text: str, n: int = 2000):
    for i in range(0, len(text), n):   # characters, so at most ~4 n bytes; mostly ASCII here
        yield text[i:i + n]


def sp_train(lines, model_type, vocab_size, threads, **kw):
    model = io.BytesIO()
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(lines), model_writer=model, model_type=model_type, vocab_size=vocab_size,
        normalization_rule_name="identity", remove_extra_whitespaces=False, add_dummy_prefix=False,
        split_by_whitespace=False, split_by_unicode_script=False, split_by_number=False, split_digits=False,
        allow_whitespace_only_pieces=True, byte_fallback=True, character_coverage=0.9995,
        bos_id=-1, eos_id=-1, pad_id=-1, unk_id=0, max_sentence_length=16384,
        num_threads=threads, minloglevel=2, **kw)
    return spm.SentencePieceProcessor(model_proto=model.getvalue())


def learned_pieces(sp):
    """Learned pieces as bytes, best first, without the byte-fallback pieces and unk."""
    out = []
    for i in range(sp.get_piece_size()):
        if sp.is_unknown(i) or sp.is_control(i) or sp.is_byte(i):
            continue
        out.append((sp.get_score(i), from_sp(sp.id_to_piece(i))))
    out.sort(key=lambda x: -x[0])
    return [b for _, b in out]


def bpt_shortest(tokens, texts):
    seg = _core.Segmenter([bytes([i]) for i in range(256)] + list(tokens))
    return sum(map(len, texts)) / sum(len(seg.encode(t)) // 4 for t in texts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="prose", choices=["prose", "pycode", "code"])
    ap.add_argument("--vocab", type=int, nargs="+", default=[4096, 16384, 32768])
    ap.add_argument("--mb", type=float, default=32)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--val-mb", type=float, default=2)
    ap.add_argument("--ours", nargs="*", help="only these of our configurations")
    ap.add_argument("--no-sp", action="store_true", help="skip SentencePiece")
    ap.add_argument("--max-piece", type=int, default=32, help="SentencePiece max piece length (characters)")
    args = ap.parse_args()
    threads = int(os.environ.get("PRUNEDBPE_THREADS", "4"))
    train = (DATA / f"{args.corpus}_train.txt").read_bytes()
    vals = {n: [(DATA / f"{args.corpus}_{n}.txt").read_bytes()[: int(args.val_mb * 2**20)]]
            for n in ("val", "valnew") if (DATA / f"{args.corpus}_{n}.txt").exists()}
    docs = sample_documents([train], int(args.mb * 2**20), 1 << 16, args.seed)
    lines = [c for d in docs for c in chunks(to_sp(d.decode("utf-8", "ignore")))]
    assert not any(NL.encode() in d or TAB.encode() in d for d in docs), "placeholder characters occur in the data"
    base = dict(corpus=args.corpus, mb=args.mb, seed=args.seed)

    def out(**kw):
        print(json.dumps({**base, **{k: round(v, 4) if isinstance(v, float) else v for k, v in kw.items()}}),
              flush=True)

    # single-byte characters SentencePiece keeps as pieces: they duplicate our byte tokens
    chars = learned_pieces(sp_train(lines, "char", 20000, threads, hard_vocab_limit=False))
    n_single = sum(len(c) == 1 for c in chars)
    for vocab in args.vocab:
        budget = vocab - 256
        for name, kw in (("plain", dict(recycle=False)), ("recycle", dict(recycle=True)),
                         ("recycle+refine", dict(recycle=True, refine=True)),
                         ("plain, space prefix", dict(recycle=False, space_prefix=True)),
                         ("recycle, space prefix", dict(recycle=True, space_prefix=True)),
                         ("recycle+refine, space prefix", dict(recycle=True, refine=True, space_prefix=True)),
                         ("plain, space prefix after words", dict(recycle=False, space_prefix="word")),
                         ("recycle+refine, space prefix after words",
                          dict(recycle=True, refine=True, space_prefix="word"))):
            if args.ours and name not in args.ours:
                continue
            t0 = time.perf_counter()
            tok = Tokenizer.train(docs, vocab, threads=threads, **{"space_prefix": False, **kw})
            toks = [t for t in tok.vocab()[256:]]
            res = dict(vocab=vocab, method=f"prunedbpe {name}", secs=round(time.perf_counter() - t0, 1),
                       tokens=len(toks), longest=max(map(len, toks)),
                       train_shortest=bpt_shortest(toks, docs))
            for vn, v in vals.items():
                res[f"{vn}_shortest"] = bpt_shortest(toks, v)
                res[f"{vn}_native"] = len(v[0]) / len(tok.encode(v[0]))
            out(**res)
        for model_type in (() if args.no_sp else ("bpe", "unigram")):
            t0 = time.perf_counter()
            # unk + 256 byte pieces + single-byte characters + the budget of real pieces
            sp = sp_train(lines, model_type, 1 + 256 + n_single + budget, threads,
                          max_sentencepiece_length=args.max_piece)
            toks = [p for p in learned_pieces(sp) if len(p) > 1][:budget]
            res = dict(vocab=vocab, method=f"sentencepiece {model_type}", secs=round(time.perf_counter() - t0, 1),
                       tokens=len(toks), longest=max(map(len, toks)),
                       train_shortest=bpt_shortest(toks, docs))
            for vn, v in vals.items():
                res[f"{vn}_shortest"] = bpt_shortest(toks, v)
                text = to_sp(v[0].decode("utf-8", "ignore"))
                res[f"{vn}_native"] = len(v[0]) / sum(len(ids) for ids in sp.encode(list(chunks(text, 20000))))
            out(**res)


if __name__ == "__main__":
    main()
