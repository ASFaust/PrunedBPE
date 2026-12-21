"""Continue prompts with a model saved by train.py. Prints token ids as JSON lines
({"prompt": [...], "ids": [...]}); the caller tokenizes the prompts and decodes the output,
since the tokenizers live in another environment than PyTorch (see show_samples.py).

    python experiments/lm/sample.py --model m.pt --prompts prompts.json > out.jsonl
"""
import argparse
import json
from types import SimpleNamespace

import torch

from model import GPT

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--prompts", required=True, help="JSON list of token-id lists")
ap.add_argument("--tokens", type=int, default=200)
ap.add_argument("--temperature", type=float, default=0.8)
ap.add_argument("--top-p", type=float, default=0.95)
ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args()
ck = torch.load(a.model, map_location="cuda")
cfg = SimpleNamespace(**ck["args"])
model = GPT(ck["vocab"], cfg).cuda().eval()
model.load_state_dict(ck["state"])
torch.manual_seed(a.seed)
for prompt in json.load(open(a.prompts)):
    ids = torch.tensor(prompt, device="cuda")[None]
    with torch.no_grad():
        for _ in range(a.tokens):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(ids[:, -cfg.ctx:])[0, -1].float() / a.temperature
            p, order = torch.softmax(logits, -1).sort(descending=True)
            p[(p.cumsum(0) - p) > a.top_p] = 0  # nucleus: the smallest set with mass top_p
            ids = torch.cat([ids, order[torch.multinomial(p / p.sum(), 1)][None]], 1)
    print(json.dumps(dict(prompt=prompt, ids=ids[0, len(prompt):].tolist())), flush=True)
