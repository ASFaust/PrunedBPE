"""Train a small GPT on one tokenization from prepare.py and report held-out **bits per byte**
(lower = better), the measure that is comparable across tokenizers. Needs PyTorch
(on the research server: /shared/work/venv/bin/python).

    CUDA_VISIBLE_DEVICES=3 python experiments/lm/train.py --data data/lm/prose_v16384 --name ours

Budget: `--epochs` = passes over the training text (equal data for both tokenizers; the one
with fewer tokens takes fewer steps), or `--steps` (equal compute).
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import GPT

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--name", required=True, help="a variant from prepare.py, e.g. standard | ours")
ap.add_argument("--layers", type=int, default=8)
ap.add_argument("--dim", type=int, default=512)
ap.add_argument("--heads", type=int, default=8)
ap.add_argument("--ctx", type=int, default=512, help="context in tokens")
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--epochs", type=float, default=4)
ap.add_argument("--steps", type=int, default=0, help="overrides --epochs")
ap.add_argument("--lr", type=float, default=6e-4)
ap.add_argument("--dropout", type=float, default=0.1)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--eval-every", type=int, default=1000)
ap.add_argument("--out", default="")
ap.add_argument("--save", default="", help="write the trained model here (for sample.py)")
args = ap.parse_args()

torch.manual_seed(args.seed)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
dev = "cuda"
data = Path(args.data)
meta = json.loads((data / "meta.json").read_text())
V = meta["vocab"]
train = torch.from_numpy(np.load(data / f"{args.name}_train.npy").astype(np.int64))
vals = {s: torch.from_numpy(np.load(data / f"{args.name}_{s}.npy").astype(np.int64))
        for s in meta["bytes"] if s != "train"}
steps = args.steps or int(args.epochs * len(train) / (args.batch * args.ctx))


model = GPT(V, args).to(dev)
nparam = sum(p.numel() for p in model.parameters())
decay = [p for p in model.parameters() if p.dim() >= 2]
other = [p for p in model.parameters() if p.dim() < 2]
opt = torch.optim.AdamW([dict(params=decay, weight_decay=0.1), dict(params=other, weight_decay=0.0)],
                        lr=args.lr, betas=(0.9, 0.95), fused=True)
warm = max(100, steps // 50)


def lr_at(i):
    if i < warm:
        return args.lr * (i + 1) / warm
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (i - warm) / max(1, steps - warm))))


@torch.no_grad()
def bits_per_byte(split, limit=None):
    """Whole held-out stream: windows of ctx tokens, stride ctx/2, each token scored once with
    at least ctx/2 tokens of context (after the start). The first token costs log2(V) bits."""
    model.eval()
    ids = vals[split][:limit] if limit else vals[split]
    nbytes = meta["bytes"][split] * len(ids) / len(vals[split])
    T, half = args.ctx, args.ctx // 2
    starts = list(range(0, max(1, len(ids) - 1 - half), half))
    nats, count = math.log(V), 1
    for b in range(0, len(starts), 128):
        ss = [s for s in starts[b:b + 128] if s + T + 1 <= len(ids)]
        tail = [s for s in starts[b:b + 128] if s + T + 1 > len(ids)]
        for group in ([ss] if ss else []) + [[s] for s in tail]:
            x = torch.stack([ids[s:s + T] for s in group]) if len(group) > 1 or group[0] + T + 1 <= len(ids) \
                else ids[group[0]:len(ids) - 1][None]
            y = torch.stack([ids[s + 1:s + 1 + x.shape[1]] for s in group])
            x, y = x.to(dev), y.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            loss = F.cross_entropy(logits.float().transpose(1, 2), y, reduction="none")
            for r, s in enumerate(group):
                lo = 0 if s == 0 else half  # the first half was scored by the previous window
                nats += loss[r, lo:].sum().item()
                count += loss.shape[1] - lo
    model.train()
    assert count == len(ids), (count, len(ids))
    return nats / math.log(2) / nbytes


print(json.dumps(dict(vars(args), params=nparam, steps=steps, train_tokens=len(train),
                      bytes_per_token={s: round(meta["bytes"][s] / meta["tokens"][args.name][s], 4) for s in meta["bytes"]})),
      flush=True)
g = torch.Generator().manual_seed(args.seed)
t0 = time.perf_counter()
model.train()
for i in range(steps):
    ix = torch.randint(0, len(train) - args.ctx - 1, (args.batch,), generator=g)
    x = torch.stack([train[j:j + args.ctx] for j in ix]).to(dev, non_blocking=True)
    y = torch.stack([train[j + 1:j + 1 + args.ctx] for j in ix]).to(dev, non_blocking=True)
    for gr in opt.param_groups:
        gr["lr"] = lr_at(i)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = F.cross_entropy(model(x).float().view(-1, V), y.view(-1))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    if (i + 1) % args.eval_every == 0 or i + 1 == steps:
        print(f"step {i + 1}/{steps}  train loss {loss.item():.3f} nats/token  val {bits_per_byte('val', 200_000):.4f} "
              f"bits/byte (lower = better, first 200k tokens)  [{time.perf_counter() - t0:.0f}s]", flush=True)
res = dict(data=str(data), name=args.name, seed=args.seed, steps=steps, epochs=round(steps * args.batch * args.ctx / len(train), 2),
           params=nparam, layers=args.layers, dim=args.dim, ctx=args.ctx, secs=round(time.perf_counter() - t0),
           bits_per_byte={s: round(bits_per_byte(s), 4) for s in vals},
           bits_per_token={})
res["bits_per_token"] = {s: round(res["bits_per_byte"][s] * meta["bytes"][s] / meta["tokens"][args.name][s], 4) for s in vals}
print("RESULT " + json.dumps(res), flush=True)
if args.save:
    torch.save(dict(state=model.state_dict(), args=vars(args), vocab=V), args.save)
if args.out:
    with open(args.out, "a") as f:
        f.write(json.dumps(res) + "\n")
