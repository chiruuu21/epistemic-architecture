"""
Trust gate: how much the model may LISTEN to a retrieved belief
(docs/GATE_DESIGN.md, approved 13 Dec 2026).

WHAT IT DOES
  The retrieved belief is in the prompt as text, exactly as in
  paste_baseline.py ("Fact: <belief>" before the question). Inside every
  attention layer, the question and answer tokens score every earlier token
  to decide how much to take from it. The gate adds one number b to the
  scores the question/answer tokens give the BELIEF's tokens:
      b > 0   listen more to the belief
      b = 0   no change: exactly the paste-in baseline
      b << 0  the belief is muted; the model answers from its own knowledge
  b is computed per layer and per attention head from what the store knows:
      b[l, h] = c[l, h] + w_sim[l, h] * (sim - theta) + w_trust[l, h] * log(weff)
  sim = how well the belief matched the question, weff = how much the store
  trusts it. 3 x layers x heads trainable numbers (GPT-2 432, Qwen2.5-3B
  1,728); the language model is frozen. All start at 0, so the untrained
  gate IS paste-in.

  Deviation from the design, on engineering grounds: the design saved each
  belief's attention memory once and re-used it in front of the question.
  Both models bake a token's POSITION into that memory (GPT-2 learned
  positions, Qwen rotary positions), so memory computed at one spot is
  slightly wrong at another. The belief therefore stays in the prompt at
  its real position; the gate, its inputs and its training are as designed.

HOW IT PLUGS IN
  transformers lets a model use a named attention function. install()
  registers "ept_gate": ordinary scaled-dot-product attention, plus the
  bias above on (query after the belief) x (key inside the belief). The
  bias for the current batch is set with gate_context(); outside it the
  function is plain attention.
"""

from __future__ import annotations

import contextlib

import torch
from transformers import AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, AttentionMaskInterface

_CTX: dict | None = None


def _gated_attention(module, query, key, value, attention_mask, **kwargs):
    ctx = _CTX
    if ctx is None:
        return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)
    B, H, Q, _ = query.shape
    K = key.shape[2]
    dev, dt = query.device, query.dtype
    qpos = torch.arange(K - Q, K, device=dev)
    kpos = torch.arange(K, device=dev)
    neg = torch.finfo(dt).min
    if attention_mask is None:
        allowed = (kpos[None, :] <= qpos[:, None])[None, None]          # (1,1,Q,K)
        add = torch.where(allowed, torch.zeros((), dtype=dt, device=dev), neg)
    elif attention_mask.dtype == torch.bool:
        add = torch.where(attention_mask, torch.zeros((), dtype=dt, device=dev), neg)
    else:
        add = attention_mask.to(dt)
    start, end = ctx["start"].to(dev), ctx["end"].to(dev)                 # (B,)
    in_fact = (kpos[None, :] >= start[:, None]) & (kpos[None, :] < end[:, None])   # (B,K)
    after = qpos[None, :] >= end[:, None]                                 # (B,Q)
    where = (after[:, :, None] & in_fact[:, None, :])[:, None]            # (B,1,Q,K)
    b = ctx["bias"][:, module.layer_idx].to(dt)[:, :, None, None]         # (B,H,1,1)
    add = add + where.to(dt) * b
    kwargs.pop("is_causal", None)
    if dev.type == "mps" and torch.is_grad_enabled():
        # MPS has no backward for scaled_dot_product_attention with a mask:
        # the same attention written out, so the gate can be trained on a Mac
        return _plain_attention(module, query, key, value, add, kwargs.get("scaling"))
    return sdpa_attention_forward(module, query, key, value, add, is_causal=False, **kwargs)


def _plain_attention(module, query, key, value, add, scaling=None):
    groups = getattr(module, "num_key_value_groups", 1)
    if groups > 1:
        key = key.repeat_interleave(groups, dim=1)
        value = value.repeat_interleave(groups, dim=1)
    scale = scaling if scaling is not None else query.shape[-1] ** -0.5
    w = torch.softmax((query @ key.transpose(-1, -2) * scale + add).float(), dim=-1).to(value.dtype)
    return (w @ value).transpose(1, 2).contiguous(), None


def install(model):
    """Switch `model` to the gated attention (plain attention until a
    gate_context is active). Every attention module must know its layer."""
    AttentionInterface.register("ept_gate", _gated_attention)
    # the padding/causal mask must be built in sdpa's format, or padded rows
    # would see their padding
    AttentionMaskInterface.register("ept_gate", ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])
    model.set_attn_implementation("ept_gate")
    if not any(hasattr(m, "layer_idx") for m in model.modules()):
        raise RuntimeError("attention modules do not expose layer_idx")
    return model


@contextlib.contextmanager
def gate_context(bias: torch.Tensor, start: torch.Tensor, end: torch.Tensor):
    """bias (B, layers, heads); start/end (B,) token span of each row's
    belief in the (padded) input. Active for every forward pass inside."""
    global _CTX
    prev = _CTX
    _CTX = {"bias": bias, "start": start, "end": end}
    try:
        yield
    finally:
        _CTX = prev


class TrustGate(torch.nn.Module):
    """b[l, h] = c + w_sim * (sim - theta) + w_trust * log(weff)."""

    def __init__(self, n_layers: int, n_heads: int, theta: float = 0.0):
        super().__init__()
        self.theta = theta
        self.c = torch.nn.Parameter(torch.zeros(n_layers, n_heads))
        self.w_sim = torch.nn.Parameter(torch.zeros(n_layers, n_heads))
        self.w_trust = torch.nn.Parameter(torch.zeros(n_layers, n_heads))

    def forward(self, sim: torch.Tensor, weff: torch.Tensor) -> torch.Tensor:
        s = (sim - self.theta)[:, None, None]
        t = torch.log(weff.clamp_min(1e-4))[:, None, None]
        return self.c[None] + self.w_sim[None] * s + self.w_trust[None] * t   # (B, L, H)


# -- prompts with a located belief span ---------------------------------------

def encode_with_span(tok, prompts: list[str], facts: list[str], device, lead: list[int] | None = None):
    """Left-padded batch of prompts plus each prompt's LAST occurrence of its
    fact as a token span [start, end) in padded coordinates."""
    lead = lead or []
    ids, spans = [], []
    for p, f in zip(prompts, facts):
        e = tok(p, return_offsets_mapping=True, add_special_tokens=False)
        a = p.rfind(f.strip())
        if a < 0:
            raise ValueError("fact not found in prompt")
        b_ = a + len(f.strip())
        toks = [k for k, (x, y) in enumerate(e["offset_mapping"]) if x < b_ and y > a]
        ids.append(lead + e["input_ids"])
        spans.append((len(lead) + toks[0], len(lead) + toks[-1] + 1))
    m = max(map(len, ids))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    x = torch.full((len(ids), m), pad, dtype=torch.long)
    mask = torch.zeros((len(ids), m), dtype=torch.long)
    start, end = torch.zeros(len(ids), dtype=torch.long), torch.zeros(len(ids), dtype=torch.long)
    for i, (q, (s, t)) in enumerate(zip(ids, spans)):
        off = m - len(q)
        x[i, off:] = torch.tensor(q)
        mask[i, off:] = 1
        start[i], end[i] = s + off, t + off
    return x.to(device), mask.to(device), start, end
