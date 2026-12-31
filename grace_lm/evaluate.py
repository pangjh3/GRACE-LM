"""Evaluate the Part I document and paired retrieval comparisons, one checkpoint at a time."""

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from .data import ROOT, TOK_SHA, check, digest
from .model import Decoder
from .schedule import POLICIES, Access


def exact_match(prediction, gold):
    def norm(x):
        return " ".join(re.findall(r"\w+", x.lower()))

    return int(norm(prediction.split("\n", 1)[0]) == norm(gold))


def rank_credit(scores, options, target):
    """Credit a correct top tie with 1/2 exactly as in the paper."""
    best = max(scores[k] for k in options if k != target)
    return float(scores[target] > best) + 0.5 * float(scores[target] == best)


@torch.inference_mode()
def evaluate_pair(model, tok, access, plan, row, item, replacement, generate=True):
    pos, at, width = item[str(len(row))]
    ids = torch.tensor(row, dtype=torch.long, device=model.device)
    ranks = []
    matches = []
    for target in item["gold"]:
        ids[at] = target
        if generate:
            z, words = model.greedy(ids, access, plan, tok)
            matches.append(exact_match(tok.decode(words), tok.decode([target])))
        else:
            h, _ = model.encode(ids, access, plan)
            z = model.scores(h[-1])
        ranks.append(rank_credit(z.log_softmax(-1), item["opts"], target))
    ids[pos : pos + width] = torch.as_tensor(
        replacement[:width].copy(), device=ids.device
    )
    h, _ = model.encode(ids, access, plan)
    absent = model.scores(h[-1]).log_softmax(-1)
    metrics = {
        "accuracy": sum(ranks) / 2,
        "both_ranked": math.prod(ranks),
        "absent": sum(rank_credit(absent, item["opts"], t) for t in item["gold"]) / 2,
    }
    if generate:
        metrics.update(em=sum(matches) / 2, both_exact=math.prod(matches))
    return metrics


def mean(records):
    return {key: sum(row[key] for row in records) / len(records) for key in records[0]}


def summarize(rows):
    avg = mean([r["scores"] for r in rows])
    if "nll" in avg:
        avg["ppl"] = math.exp(avg["nll"])
    return avg


@torch.inference_mode()
def evaluate(
    model, tok, access, test, prompts, items, task, seeds, native, limit, generate
):
    # Keep the original question index to share draws across checkpoints.
    count = {}
    records = []
    if task == "a1":
        selected = [(j, "document") for j in range(len(test))]
    else:
        selected = [
            (j, r["task"])
            for j, r in enumerate(items)
            if not r["cal"] and r["task"] in ("single", "natural")
        ]
    for j, family in selected:
        if limit is not None and count.get(family, 0) >= limit:
            continue
        count[family] = count.get(family, 0) + 1
        scores = []
        for seed in seeds:
            key = 100000 * seed + j
            if task == "a1":
                ids = torch.tensor(test[j], dtype=torch.long, device=model.device)
                plan = model.plan(access, len(ids), key, native)
                scores.append(
                    {"nll": model.nll(ids, access, plan, tail=512).mean().item()}
                )
            else:
                plan = model.plan(
                    access, len(prompts[j]) + (16 if generate else 0), key, native
                )
                scores.append(
                    evaluate_pair(
                        model,
                        tok,
                        access,
                        plan,
                        prompts[j],
                        items[j],
                        test[j % len(test)],
                        generate,
                    )
                )
        records.append({"index": j, "family": family, "scores": mean(scores)})
        if len(records) % 10 == 0:
            print(f"{len(records)} units scored", flush=True)
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--data", type=Path, default=Path("local/data"))
    p.add_argument("--task", choices=["a1", "retrieval"], required=True)
    p.add_argument("--policy", choices=POLICIES, required=True)
    p.add_argument("--budget", type=int, choices=[32, 128], default=32)
    p.add_argument(
        "--limit", type=int, help="Documents or pairs per family for a pilot"
    )
    p.add_argument("--native", type=Path, default=Path("build/schedule.so"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.limit is not None and args.limit < 1:
        p.error("limit must be positive")
    if args.out.exists():
        raise FileExistsError(args.out)
    index = json.loads((ROOT / "configs/coordinates.json").read_text())
    check(args.data / "test.npy", index["test"]["sha256"])
    check(args.model / "tokenizer.json", TOK_SHA)
    test = np.load(args.data / "test.npy", mmap_mode="r", allow_pickle=False)
    prompts = items = None
    if args.task == "retrieval":
        check(args.data / "b4096.npy", index["retrieval"]["prompts_sha256"])
        check(args.data / "items.json", index["retrieval"]["items_sha256"])
        prompts = np.load(args.data / "b4096.npy", mmap_mode="r", allow_pickle=False)
        items = json.loads((args.data / "items.json").read_text())
    access = Access(
        args.policy, budget=args.budget if args.policy not in ("dense", "recent") else 0
    )
    seeds = [0] if args.policy in ("dense", "recent") else [101, 102, 103]
    dtype = torch.float16 if args.device.startswith("cuda") else torch.float32
    model = Decoder.load(args.model, args.device, dtype).eval()
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    generate = args.policy in ("dense", "recent") or (
        args.policy == "rotate" and args.budget == 32
    )
    records = evaluate(
        model,
        tokenizer,
        access,
        test,
        prompts,
        items,
        args.task,
        seeds,
        args.native,
        args.limit,
        generate,
    )
    result = {
        "task": args.task,
        "policy": vars(access),
        "seeds": seeds,
        "dtype": str(dtype),
        "weights_sha256": digest(args.model / "model.safetensors"),
        "limit": args.limit,
        "n": len(records),
        "summary": summarize(records),
        "records": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        f.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
