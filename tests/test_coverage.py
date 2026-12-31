import json
from pathlib import Path

import torch

from grace_lm.coverage import draws, visibility_stats


def test_coverage_counts():
    torch.set_num_threads(1)
    positions = json.loads(Path("configs/answer_positions.json").read_text())
    assert len(positions) == len(dict(positions)) == 80
    d = draws(10100000, 4)
    assert torch.equal(d["random"][:, 0], d["rotate"][:, 0])
    assert torch.equal(d["static"][:, 0], d["rotate"][:, 0])
    for row in d["rotate"]:
        assert torch.unique(row).numel() == 17 * 32
    assert visibility_stats(d["rotate"], d["rotate"][0, 0, 0])[1] == 1.0
    assert visibility_stats(d["static"], 4016)[1] == 0.0
    assert torch.equal(d["static"][:, 0], d["static"][:, -1])
