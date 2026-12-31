import torch
from transformers import LlamaConfig, LlamaForCausalLM

from grace_lm.evaluate import evaluate_pair
from grace_lm.model import Decoder
from grace_lm.schedule import Access


class ToyTokenizer:
    def decode(self, words):
        return " ".join(map(str, words))


def test_pair_without_candidate_restriction():
    torch.set_num_threads(1)
    model = Decoder(
        LlamaForCausalLM(
            LlamaConfig(
                vocab_size=40,
                hidden_size=32,
                num_attention_heads=4,
                num_key_value_heads=2,
                num_hidden_layers=1,
                intermediate_size=48,
                tie_word_embeddings=True,
                max_position_embeddings=64,
            )
        )
    ).eval()
    a = Access("rotate", 5, 3, 3)
    plan = model.plan(a, 36, 101)
    row = list(range(17, 37))
    item = {"20": [1, 2, 3], "opts": [19, 22, 24, 26], "gold": [19, 22]}
    out = evaluate_pair(model, ToyTokenizer(), a, plan, row, item, [25] * 5)
    assert set(out) == {"accuracy", "both_ranked", "absent", "em", "both_exact"}
    assert all(0 <= v <= 1 for v in out.values())
    assert row[2] == 19
