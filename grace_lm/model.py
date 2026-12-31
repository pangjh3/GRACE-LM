"""Single-document reference decoder for the SmolLM2 Llama architecture.

Absolute positions are unchanged. The cache contains all past keys and values.
The implementation uses SDPA with a visibility mask, not a speed benchmark.
"""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM

from .schedule import Access

# Text scoring convention shared by the five matched checkpoints.
EXCLUDED_IDS = (16,)


def visibility(access, start, stop, far, device):
    """One head-shared local mask. Include the current query in the window."""
    query = torch.arange(start, stop, device=device)[:, None]
    key = torch.arange(stop, device=device)[None, :]
    causal = key <= query
    if access.policy == "dense":
        return causal
    local = (key >= access.prefix) & (query - key < access.window)
    base = causal & ((query < access.prefix) | local)
    if far is None or stop <= access.prefix:
        return base
    a = max(start, access.prefix)
    # far has [positions after prefix, kv heads, budget].
    slots = far[a - access.prefix : stop - access.prefix].transpose(0, 1).long()
    mask = base.expand(slots.shape[0], -1, -1).clone()
    mask[:, a - start :].scatter_(2, slots, True)
    return mask


class Decoder(nn.Module):
    """Wrap a tied, full-RoPE LlamaForCausalLM, with no new learned parameters."""

    def __init__(self, backbone):
        super().__init__()
        self.lm = backbone
        cfg = backbone.config
        self.heads = cfg.num_attention_heads
        self.kv = cfg.num_key_value_heads
        self.dim = cfg.hidden_size // self.heads
        self.depth = cfg.num_hidden_layers
        if (
            cfg.model_type != "llama"
            or self.heads % self.kv
            or self.dim != 2 * backbone.model.rotary_emb.inv_freq.numel()
            or backbone.lm_head.weight is not backbone.model.embed_tokens.weight
        ):
            raise ValueError("Expected a tied SmolLM2 Llama backbone with full RoPE")

    @classmethod
    def load(cls, path, device="cpu", dtype=torch.float32):
        lm = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, dtype=torch.float32, trust_remote_code=False
        )
        # Preserve fp32 frequencies even when casting weights for evaluation.
        inv = lm.model.rotary_emb.inv_freq.float().clone()
        lm.to(device=device, dtype=dtype)
        lm.model.rotary_emb.inv_freq = inv.to(device)
        return cls(lm)

    @property
    def device(self):
        return self.lm.lm_head.weight.device

    def plan(self, access, length, seed, native=None):
        if length > self.lm.config.max_position_embeddings:
            raise ValueError("Requested context exceeds the model's position limit")
        x = access.indices(length, self.depth, self.kv, seed, native)
        return None if x is None else torch.from_numpy(x).to(self.device)

    def _layer(self, x, layer, access, start, far, cos, sin, past):
        a = layer.self_attn
        z = layer.input_layernorm(x)

        def project(projection, nheads, rotate=True):
            y = projection(z).reshape(1, -1, nheads, self.dim).transpose(1, 2)
            if not rotate:
                return y
            left, right = y.chunk(2, -1)
            return y * cos + torch.cat((-right, left), dim=-1) * sin

        q = project(a.q_proj, self.heads)
        k = project(a.k_proj, self.kv)
        v = project(a.v_proj, self.kv, False)
        if past is not None:
            k = torch.cat((past[0], k), 2)
            v = torch.cat((past[1], v), 2)
        group = self.heads // self.kv
        dense = access.policy == "dense" and not start
        mask = None
        if not dense:
            mask = visibility(access, start, k.size(2), far, x.device)
            if mask.ndim == 3:
                mask = mask.repeat_interleave(group, 0)
        context = F.scaled_dot_product_attention(
            q,
            k.repeat_interleave(group, 1),
            v.repeat_interleave(group, 1),
            attn_mask=mask,
            is_causal=dense,
        )
        x = x + a.o_proj(context.transpose(1, 2).reshape_as(x))
        return x + layer.mlp(layer.post_attention_layernorm(x)), (k, v)

    def encode(self, ids, access: Access, plan, past=None, cache=False):
        if ids.ndim != 1 or ids.numel() == 0:
            raise ValueError("Expected a nonempty vector of token IDs")
        start = 0 if past is None else past[0][0].size(2)
        stop = start + ids.numel()
        if stop > self.lm.config.max_position_embeddings:
            raise ValueError("Position limit exceeded")
        if access.policy != "dense" and stop > access.prefix:
            slots = 0 if access.policy == "recent" else access.budget
            if (
                plan is None
                or plan.size(0) < stop - access.prefix
                or plan.shape[1:] != (self.depth, self.kv, slots)
            ):
                raise ValueError("Schedule is missing or does not match this document")
        if self.training and (cache or past is not None):
            raise ValueError("Caching requires eval mode")
        base = self.lm.model
        x = base.embed_tokens(ids[None])
        dtype = (
            torch.get_autocast_dtype(x.device.type)
            if torch.is_autocast_enabled(x.device.type)
            else x.dtype
        )
        with torch.autocast(x.device.type, enabled=False):
            phase = torch.outer(
                torch.arange(start, stop, device=x.device, dtype=torch.float32),
                base.rotary_emb.inv_freq.float(),
            ).repeat(1, 2)
            cos, sin = phase.cos().to(dtype), phase.sin().to(dtype)
        states = []
        for i, layer in enumerate(base.layers):
            # Explicit arguments ensure checkpoint replay uses the original draw.
            args = (
                x,
                layer,
                access,
                start,
                None if plan is None else plan[:, i],
                cos,
                sin,
                None if past is None else past[i],
            )
            if self.training:
                x, kv = checkpoint(
                    self._layer, *args, use_reentrant=False, preserve_rng_state=False
                )
            else:
                x, kv = self._layer(*args)
            if cache:
                states.append(kv)
        return base.norm(x)[0], states

    def scores(self, h):
        z = self.lm.lm_head(h).float()
        z[..., list(EXCLUDED_IDS)] = -torch.inf
        return z

    def _loss(self, x, y):
        return F.cross_entropy(self.scores(x), y, reduction="none")

    def nll(self, ids, access, plan, tail=None):
        """One loss per target. The first token has no preceding context."""
        n = len(ids) - 1 if tail is None else tail
        if not 0 < n < len(ids):
            raise ValueError("Invalid number of targets")
        h, _ = self.encode(ids, access, plan)
        out = []
        for x, y in zip(h[-n - 1 : -1].split(512), ids[-n:].split(512), strict=True):
            if self.training:
                out.append(checkpoint(self._loss, x, y, use_reentrant=False))
            else:
                out.append(self._loss(x, y))
        return torch.cat(out)

    @torch.inference_mode()
    def greedy(self, ids, access, plan, tokenizer, limit=16, first_line=True):
        """Return unmodified first-step scores and generated IDs for the same prompt."""
        h, cache = self.encode(ids, access, plan, cache=True)
        first = self.scores(h[-1])
        scores = first
        words = []
        for i in range(limit):
            token = int(scores.argmax())
            if token == self.lm.config.eos_token_id:
                break
            words.append(token)
            if i + 1 == limit or (first_line and "\n" in tokenizer.decode(words)):
                break
            h, cache = self.encode(
                ids.new_tensor([token]), access, plan, past=cache, cache=True
            )
            scores = self.scores(h[-1])
        return first, words
