"""Fixed-prompt coverage diagnostic used in Figure 8.

All queries are existing positions of a 4,096-token prompt. The geometry of
the masks and the location of each answer suffice for the two left panels.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import ROOT, check
from .evaluate import rank_credit
from .model import Decoder
from .schedule import Access

POOL = 4016
WIDTH = 17
BUDGET = 32
SEEDS = (101, 102, 103)


def draws(seed, groups):
    """Same first draw across policies. Each mask row has 32 distinct keys."""
    rng = torch.Generator().manual_seed(seed + 891)
    order = torch.rand(90, POOL, generator=rng).argsort(-1)
    cycle = order[:groups, : WIDTH * BUDGET].reshape(groups, WIDTH, BUDGET)
    # The original generator materialized all 90 rows before tying heads.
    values = torch.randint(0, 2**30, (90, WIDTH - 1, POOL), generator=rng)
    shuffled = values[:groups].topk(BUDGET, dim=-1).indices
    return {
        "rotate": cycle,
        "random": torch.cat((cycle[:, :1], shuffled), dim=1),
        "static": cycle[:, :1].expand_as(cycle),
    }


def visibility_stats(x, at):
    unique = torch.unique(x)
    return len(unique) / POOL, float((unique == at).any())


@torch.inference_mode()
def rank_question(model, ids, item, seed, draws_by_policy, counts, native):
    """Encode the common part once per version and replay the final question."""
    a = Access("rotate")
    plan = model.plan(a, len(ids), seed, native)
    assert model.depth * model.kv == 90
    x = torch.tensor(ids, dtype=torch.long, device=model.device)
    acc = {}
    for gold in item["gold"]:
        x[item["4096"][1]] = gold
        _, past = model.encode(x[:-WIDTH], a, plan, cache=True)
        for policy, draw in draws_by_policy.items():
            for n in counts:
                # Inactive rows repeat their visible diagonal in the Boolean
                # mask, leaving exactly the local window.
                local = torch.arange(len(x) - WIDTH, len(x), device=x.device)
                plan[-WIDTH:] = local[:, None, None, None]
                active = draw[torch.arange(90) % len(draw), :n].transpose(0, 1)
                plan[-n:] = active.reshape(n, model.depth, model.kv, BUDGET).to(
                    x.device
                )
                h, _ = model.encode(x[-WIDTH:], a, plan, past=past)
                scores = model.scores(h[-1]).log_softmax(-1)
                key = (policy, n)
                acc[key] = acc.get(key, 0) + rank_credit(scores, item["opts"], gold) / 2
    return acc


def run(positions, groups, counts, model=None, prompts=None, items=None, native=None):
    totals = {}
    for pair in positions:
        j, at = pair
        for s in SEEDS:
            seed = 100000 * s + j
            selections = draws(seed, groups)
            acc = {}
            if model is not None:
                if items[j]["4096"][1] != at:
                    raise ValueError("Inconsistent evidence coordinates")
                acc = rank_question(
                    model, prompts[j], items[j], seed, selections, counts, native
                )
            for policy, draw in selections.items():
                for n in counts:
                    key = policy, n
                    record = list(visibility_stats(draw[:, :n], at))
                    if acc:
                        record.append(acc[key])
                    totals.setdefault(key, []).append(record)
    return [
        {
            "policy": p,
            "positions": n,
            "groups": groups,
            **dict(
                zip(("coverage", "hit_rate", "accuracy"), np.mean(xs, axis=0).tolist())
            ),
        }
        for (p, n), xs in totals.items()
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--groups", type=int, choices=[1, 4, 90], default=4)
    p.add_argument("--model", type=Path, help="Also score choices for this checkpoint")
    p.add_argument("--data", type=Path, default=Path("local/data"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--native", type=Path, default=Path("build/schedule.so"))
    args = p.parse_args()
    torch.set_num_threads(1)
    positions = json.loads((ROOT / "configs/answer_positions.json").read_text())
    model = items = prompts = None
    if args.model:
        index = json.loads((ROOT / "configs/coordinates.json").read_text())["retrieval"]
        check(args.data / "items.json", index["items_sha256"])
        check(args.data / "b4096.npy", index["prompts_sha256"])
        items = json.loads((args.data / "items.json").read_text())
        prompts = np.load(args.data / "b4096.npy", allow_pickle=False)
        dtype = torch.float16 if args.device.startswith("cuda") else torch.float32
        model = Decoder.load(args.model, args.device, dtype).eval()
    results = run(
        positions, args.groups, [1, 2, 3, 5, 9, 17], model, prompts, items, args.native
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
