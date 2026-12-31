"""Generate with a local SmolLM2 checkpoint. No network access."""

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .model import Decoder
from .schedule import POLICIES, Access


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("prompt")
    p.add_argument("--policy", choices=POLICIES, default="rotate")
    p.add_argument("--prefix", type=int, default=512)
    p.add_argument("--window", type=int, default=64)
    p.add_argument("--budget", type=int, default=32)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--native", type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    model = Decoder.load(args.model, args.device).eval()
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    a = Access(args.policy, args.prefix, args.window, args.budget)
    ids = torch.tensor(
        tok.encode(args.prompt, add_special_tokens=False).ids,
        device=model.device,
        dtype=torch.long,
    )
    if not len(ids) or args.tokens < 1:
        p.error("Supply a nonempty prompt and at least one requested token.")
    n = len(ids) + args.tokens - 1
    plan = model.plan(a, n, args.seed, args.native)
    if a.policy != "dense" and n <= a.prefix:
        print("All queries are inside the dense prefix.")
    _, words = model.greedy(ids, a, plan, tok, args.tokens, first_line=False)
    print(args.prompt + tok.decode(words))


if __name__ == "__main__":
    main()
