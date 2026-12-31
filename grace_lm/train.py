"""Single-GPU continued pretraining. See docs/experiments.md for the recipe."""

import argparse
import json
import math
import os
import shutil
import tempfile
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from .data import ROOT, TOK_SHA, check, digest
from .model import Decoder
from .schedule import Access


def lr_factor(step, total, warmup):
    warm = max(1, math.ceil(total * warmup))
    if step <= warm:
        return step / warm
    return 0.55 + 0.45 * math.cos(math.pi * (step - warm) / (total - warm))


def precision(device):
    if device.type == "cuda":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("The training recipe needs a BF16-capable GPU")
        return torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False)
    return nullcontext()


def access_for(cfg, policy):
    a = cfg["attention"]
    return Access(
        policy,
        a["dense_document_prefix"],
        a["recent_window"],
        a["far_budget_per_kv_head"],
    )


def step_data(model, row, access, seed, native):
    ids = torch.tensor(row, dtype=torch.long, device=model.device)
    plan = model.plan(access, len(ids), seed, native)
    return ids, plan


@torch.inference_mode()
def validation(model, rows, access, native, seed):
    model.eval()
    scores = []
    for j, row in enumerate(rows):
        ids, plan = step_data(model, row, access, seed + 1009 * j + 1, native)
        with precision(model.device):
            scores.append(model.nll(ids, access, plan).mean().item())
    model.train()
    return sum(scores) / len(scores)


def save(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def fit(
    model, cfg, access, train, val, out, native=None, resume=False, stop_after=None
):
    """Persist optimizer and weights at completed update boundaries only."""
    c = cfg["train"]
    steps, n = c["updates"], c["accumulate"]
    if len(train) != steps * n or not len(val):
        raise ValueError("Crop count does not match recipe")
    if stop_after is not None and not 1 <= stop_after <= steps:
        raise ValueError("stop-after is an absolute update number")
    out.mkdir(exist_ok=resume, parents=True)
    progress = out / "progress.pt"
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=c["backbone_peak_lr"],
        betas=tuple(c["betas"]),
        weight_decay=c["weight_decay"],
        fused=model.device.type == "cuda",
    )
    record = {
        "config": cfg,
        "access": vars(access),
        "sampler": "c++" if native and access.policy != "dense" else "python",
    }
    start = 0
    if resume:
        state = torch.load(progress, map_location="cpu", weights_only=True)
        if state["record"] != record:
            raise ValueError("Cannot resume a different run")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start = state["step"]
        if stop_after is not None and stop_after <= start:
            raise ValueError("stop-after must exceed the saved update")
        del state
    else:
        (out / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    model.train()
    for step in range(start + 1, (stop_after or steps) + 1):
        lr = c["backbone_peak_lr"] * lr_factor(step, steps, c["warmup_fraction"])
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss_value = 0
        for j in range((step - 1) * n, step * n):
            ids, plan = step_data(
                model, train[j], access, cfg["seed"] + 100_000_001 + 1009 * j, native
            )
            with precision(model.device):
                loss = model.nll(ids, access, plan).mean() / n
            loss.backward()
            loss_value += loss.detach().item()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), c["gradient_clip"], error_if_nonfinite=True
        )
        opt.step()
        metrics = {"step": step, "lr": lr, "nll": loss_value, "grad_norm": float(norm)}
        if step % c["validate_interval_updates"] == 0 or step == steps:
            seeds = (
                (101, 102, 103)
                if step == steps and access.policy != "dense"
                else (101,)
            )
            metrics["val_nll"] = [
                validation(model, val, access, native, s) for s in seeds
            ]
        if step % c["resume_interval_updates"] == 0 or step in (steps, stop_after):
            save(
                progress,
                {
                    "step": step,
                    "record": record,
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                },
            )
        line = json.dumps(metrics, allow_nan=False)
        print(line, flush=True)
        with (out / "metrics.jsonl").open("a") as f:
            print(line, file=f)
    return max(start, stop_after or steps) == steps


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path("local/base"))
    p.add_argument("--data", type=Path, default=Path("local/data"))
    p.add_argument(
        "--policy", required=True, choices=["dense", "static", "random", "rotate"]
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--native", type=Path, default=Path("build/schedule.so"))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-after", type=int)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    cfg = json.loads((ROOT / "paper/data/train.json").read_text())
    index = json.loads((ROOT / "configs/coordinates.json").read_text())
    check(args.base / "model.safetensors", cfg["base"]["weights_sha256"])
    check(args.base / "tokenizer.json", TOK_SHA)
    check(args.data / "train.npy", index["train"]["sha256"])
    check(args.data / "val.npy", index["val"]["sha256"])
    cfg["attention"]["policy"] = args.policy
    torch.manual_seed(cfg["seed"])
    model = Decoder.load(args.base, args.device)
    assert (
        sum(p.numel() for p in model.parameters())
        == cfg["base"]["parameter_count_tied"]
    )
    final = args.out / "final"
    if final.exists():
        raise FileExistsError(final)
    arrays = [
        np.load(args.data / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        for name in ["train", "val"]
    ]
    done = fit(
        model,
        cfg,
        access_for(cfg, args.policy),
        *arrays,
        args.out,
        args.native,
        args.resume,
        args.stop_after,
    )
    if done:
        with tempfile.TemporaryDirectory(dir=args.out) as tmp:
            export = Path(tmp) / "export"
            model.lm.save_pretrained(export, safe_serialization=True)
            for path in args.base.glob("tokenizer*.json"):
                shutil.copyfile(path, export / path.name)
            shutil.copyfile(args.out / "run.json", export / "access.json")
            export.rename(final)
        print("Saved", final, digest(final / "model.safetensors"))


if __name__ == "__main__":
    main()
