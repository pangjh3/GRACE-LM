"""Stratified paired bootstrap. Positive differences mean left minus right."""

import argparse
import json
from pathlib import Path

import numpy as np


def compare(left, right, seed=42, draws=5000):
    if left["task"] != right["task"]:
        raise ValueError("Choose two runs on the same task")

    def index(x):
        records = {(r["family"], r["index"]): r["scores"] for r in x["records"]}
        if not records or len(records) != len(x["records"]):
            raise ValueError("Empty or duplicate evaluation units")
        return records

    a, b = index(left), index(right)
    if a.keys() != b.keys():
        raise ValueError("Unpaired units")
    rng = np.random.default_rng(seed)
    units = sorted(a)
    keys = sorted(a[units[0]].keys() & b[units[0]].keys())
    result = {}
    for k in keys:
        samples = np.zeros(draws)
        scale = 1.0 if k == "nll" else 100.0
        delta = {u: scale * (a[u][k] - b[u][k]) for u in units}
        for family in sorted({f for f, _ in units}):
            x = [d for (f, _), d in delta.items() if f == family]
            samples += rng.choice(x, (draws, len(x)), replace=True).sum(axis=1)
        result[k] = {
            "mean": sum(delta.values()) / len(delta),
            "ci95": np.quantile(samples / len(delta), [0.025, 0.975]).tolist(),
            "unit": "nats/token" if k == "nll" else "percentage points",
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            compare(
                json.loads(args.left.read_text()), json.loads(args.right.read_text())
            ),
            indent=2,
        )
    )
