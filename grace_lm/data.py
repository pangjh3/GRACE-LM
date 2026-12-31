"""Rebuild the exact ordered document crops and paired retrieval inputs."""

import argparse
import hashlib
import json
import tempfile
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
SQUAD = "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json"
QA_SHA = "3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955"
TOK_SHA = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(path, expected):
    if digest(path) != expected:
        raise ValueError(
            f"SHA-256 mismatch for {path}. Check file revision and tokenizer."
        )


def download_base(out):
    from huggingface_hub import snapshot_download

    base = json.loads((ROOT / "paper/data/train.json").read_text())["base"]
    snapshot_download(
        base["id"],
        revision=base["revision"],
        local_dir=out,
        allow_patterns=["config.json", "model.safetensors", "tokenizer*.json"],
    )
    check(out / "model.safetensors", base["weights_sha256"])
    check(out / "tokenizer.json", TOK_SHA)


def download_inputs(out):
    from huggingface_hub import hf_hub_download

    out.mkdir(exist_ok=True, parents=True)
    for name, spec in json.loads((ROOT / "configs/sources.json").read_text()).items():
        repo, revision, key, expected = spec
        dest = out / f"{name}.parquet"
        if not dest.exists():
            source = Path(
                hf_hub_download(repo, key, revision=revision, repo_type="dataset")
            )
            check(source, expected)
            dest.symlink_to(source.resolve())
        check(dest, expected)
    qa = out / "train-v1.1.json"
    if not qa.exists():
        with urllib.request.urlopen(SQUAD, timeout=120) as response:
            blob = response.read()
        if hashlib.sha256(blob).hexdigest() != QA_SHA:
            raise ValueError("Unexpected SQuAD file")
        qa.write_bytes(blob)
    check(qa, QA_SHA)


def selected_rows(path, wanted):
    """Only materialize requested rows. Indices are zero based within each shard."""
    import pyarrow.parquet as pq

    remaining = set(wanted)
    start = 0
    for batch in pq.ParquetFile(path).iter_batches(columns=["text"], batch_size=512):
        if not remaining:
            break
        for i in range(batch.num_rows):
            row = start + i
            if row in remaining:
                remaining.remove(row)
                yield row, batch.column(0)[i].as_py()
        start += batch.num_rows
    if remaining:
        raise ValueError(f"{len(remaining)} rows missing in {path}")


def rebuild(tokenizer, raw, index):
    """Replay the published allocation, including the source interleave order."""
    arrays = {}
    where = defaultdict(dict)
    for split in ("train", "val", "test"):
        crops = index[split]["crops"]
        arrays[split] = np.empty((len(crops), 4096), dtype="<u2")
        for i, (row, offset) in enumerate(crops):
            name = ("pdf", "web")[i % 2]
            if row in where[name]:
                raise ValueError("Repeated source row")
            where[name][row] = (split, i, offset)
    fill_rows = index["retrieval"]["filler_rows"]
    if set(fill_rows).intersection(where["web"]):
        raise ValueError("Retrieval backgrounds overlap document split")
    fillers = {}
    tokenizer.no_padding()
    tokenizer.no_truncation()
    for name, records in where.items():
        wanted = set(records)
        if name == "web":
            wanted.update(fill_rows)
        for row, text in selected_rows(raw / f"{name}.parquet", wanted):
            tokenizer.encode_special_tokens = row in records
            ids = tokenizer.encode(text, add_special_tokens=False).ids
            if row in records:
                split, i, start = records[row]
                arrays[split][i] = ids[start : start + 4096]
            else:
                fillers[row] = ids[:8192]
    tokenizer.encode_special_tokens = False
    return arrays, [fillers[row] for row in fill_rows]


def prepare(model, raw, directory):
    from .questions import assemble, questions

    index = json.loads((ROOT / "configs/coordinates.json").read_text())
    if directory.exists():
        raise FileExistsError(f"Choose a new output path instead of {directory}")
    check(model / "tokenizer.json", TOK_SHA)
    for name, spec in json.loads((ROOT / "configs/sources.json").read_text()).items():
        check(raw / f"{name}.parquet", spec[-1])
    check(raw / "train-v1.1.json", QA_SHA)
    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    arrays, fill = rebuild(tok, raw, index)
    rows = questions(tok, raw / "train-v1.1.json")
    prompts, items = assemble(rows, fill)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
        ready = Path(tmp) / "prepared"
        ready.mkdir()
        for name, x in arrays.items():
            target = ready / f"{name}.npy"
            np.save(target, x, allow_pickle=False)
            check(target, index[name]["sha256"])
        np.save(ready / "b4096.npy", prompts, allow_pickle=False)
        (ready / "items.json").write_text(json.dumps(items))
        check(ready / "b4096.npy", index["retrieval"]["prompts_sha256"])
        check(ready / "items.json", index["retrieval"]["items_sha256"])
        ready.rename(directory)
    print(f"Verified and saved inputs in {directory}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["base", "sources", "prepare"])
    p.add_argument("--model", type=Path, default=Path("local/base"))
    p.add_argument("--raw", type=Path, default=Path("local/raw"))
    p.add_argument("--out", type=Path, default=Path("local/data"))
    args = p.parse_args()
    if args.command == "base":
        download_base(args.model)
    elif args.command == "sources":
        download_inputs(args.raw)
    else:
        prepare(args.model, args.raw, args.out)


if __name__ == "__main__":
    main()
