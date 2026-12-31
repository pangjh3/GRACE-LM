import json
from pathlib import Path

import pytest
import torch

from grace_lm.compare import compare
from grace_lm.evaluate import exact_match, rank_credit, summarize


def test_answer_space():
    assert exact_match("GREEN.\nA second line", " green") == 1
    assert exact_match("It is green.", " green") == 0
    assert rank_credit(torch.tensor([1.0, 0.0, 1.0, 5.0]), [0, 1, 2], 0) == 0.5
    assert rank_credit(torch.tensor([1.0, 0.0, 0.0, 5.0]), [0, 1, 2], 0) == 1


def test_paired_units():
    a = {
        "task": "retrieval",
        "records": [{"index": 0, "family": "single", "scores": {"em": 1.0}}],
    }
    b = {
        "task": "retrieval",
        "records": [{"index": 0, "family": "single", "scores": {"em": 0.5}}],
    }
    assert compare(a, b)["em"]["ci95"] == [50.0, 50.0]
    b["records"][0]["index"] = 1
    with pytest.raises(ValueError):
        compare(a, b)
    assert summarize([{"scores": {"nll": 0.0}}])["ppl"] == 1


def test_recipe_allocation():
    d = json.loads(Path("configs/coordinates.json").read_text())
    seen = set()
    for key, count in [("train", 12208), ("val", 32), ("test", 128)]:
        rows = d[key]["crops"]
        assert len(rows) == count
        for i, (row, offset) in enumerate(rows):
            assert min(row, offset) >= 0 and (i % 2, row) not in seen
            seen.add((i % 2, row))
    assert all((1, j) not in seen for j in d["retrieval"]["filler_rows"])
    assert len(set(d["retrieval"]["filler_rows"])) == 20
