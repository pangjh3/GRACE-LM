import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from grace_lm.model import Decoder, visibility
from grace_lm.schedule import POLICIES, Access
from grace_lm.train import fit


@pytest.fixture
def model():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=2,
        intermediate_size=48,
        max_position_embeddings=128,
        tie_word_embeddings=True,
        attention_dropout=0.0,
    )
    return Decoder(LlamaForCausalLM(config)).eval()


def test_recent_starts_at_prefix():
    m = visibility(Access("recent", 5, 3, 0), 0, 9, None, "cpu")
    assert m[4].nonzero().flatten().tolist() == list(range(5))
    assert m[5].nonzero().flatten().tolist() == [5]
    assert m[8].nonzero().flatten().tolist() == [6, 7, 8]


def test_dense_matches_stock(model):
    ids = torch.arange(20, 40)
    with torch.no_grad():
        hidden, _ = model.encode(ids, Access("dense"), None)
        ref = model.lm(ids[None], use_cache=False).logits[0]
        torch.testing.assert_close(model.lm.lm_head(hidden), ref, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("policy", POLICIES)
def test_cached_equals_full(model, policy):
    ids = torch.arange(25, 43)
    a = Access(policy, 5, 3, 3)
    plan = model.plan(a, len(ids), 101)
    with torch.no_grad():
        expected, _ = model.encode(ids, a, plan)
        cache = None
        for i, token in enumerate(ids):
            single, cache = model.encode(token[None], a, plan, past=cache, cache=True)
            torch.testing.assert_close(expected[i], single[0], atol=1e-5, rtol=1e-5)
        assert cache[-1][0].shape[2] == len(ids)
        nll = model.nll(ids, a, plan, tail=5)
        ref = torch.nn.functional.cross_entropy(
            model.scores(expected[-6:-1]), ids[-5:], reduction="none"
        )
        torch.testing.assert_close(nll, ref)


@pytest.mark.parametrize("policy", ["dense", "static", "random", "rotate"])
def test_resumption_and_export(model, tmp_path, policy):
    recipe = json.loads(Path("paper/data/train.json").read_text())
    recipe["train"].update(updates=2, accumulate=2)
    rows = np.arange(20, 40)[None, :].repeat(4, 0)
    a = Access(policy, 6, 4, 3)
    second = copy.deepcopy(model)
    assert fit(model, recipe, a, rows, rows[:1], tmp_path / "whole")
    part = tmp_path / "split"
    assert not fit(second, recipe, a, rows, rows[:1], part, stop_after=1)
    resumed = copy.deepcopy(model)
    assert fit(resumed, recipe, a, rows, rows[:1], part, resume=True)
    for x, y in zip(model.parameters(), resumed.parameters(), strict=True):
        torch.testing.assert_close(x, y, rtol=0, atol=0)
    resumed.lm.save_pretrained(tmp_path / "export")
    reloaded = Decoder.load(tmp_path / "export")
    assert reloaded.lm.lm_head.weight is reloaded.lm.model.embed_tokens.weight
