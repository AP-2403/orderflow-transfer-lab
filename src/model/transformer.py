"""~40M Llama-style decoder (METHODS.md §3) with the B-flat head.

Spec, frozen: 12 layers, d_model 512, MLP 2048, 8 heads, 2 KV heads (GQA),
context 1024, RMSNorm, SwiGLU, RoPE. Output: a single softmax over the 16,384
composite vocabulary, flat cross-entropy (B-flat).

Tabular input embedding (METHODS.md §3): each of [i_l, i_venue, i_Δp, i_trade]
gets its own embedding table; the four vectors are concatenated and linearly
projected to d_model.

LAYER-NORM AFFINE PARAMETERS. The A2 freeze decision is not due until Week 5, but
the code has to encode an answer regardless, so it is made explicit rather than
incidental:

  * Every RMSNorm here carries a learnable affine `weight` (Llama convention; no
    bias, which RMSNorm does not have).
  * They are registered in the `body` parameter group, NOT the `interface` group.
    `param_groups()` is the single place that mapping is defined, and `adapt.py`
    will consume it in Week 5.
  * `norm_f` — the FINAL norm before the output head — is also body, even though
    it sits adjacent to the head. Its output feeds the head for every token, so
    calling it "interface" would let A2 rescale the body's entire output
    representation, which is exactly the confound A2 exists to exclude.

That is a defensible default, not a resolved decision: Lu et al. (2022) finetune
layer-norm affines and find it matters, so freezing them makes our A2 strictly
more conservative than theirs. Recorded in STATUS.md; revisit in Week 5.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    # composite trade token (predicted)
    vocab_size: int = 16384
    # contextual inputs (conditioning only, never predicted)
    n_liquidity: int = 3
    n_venue: int = 2
    n_level: int = 32
    # transformer
    n_layer: int = 12
    d_model: int = 512
    d_ff: int = 2048
    n_head: int = 8
    n_kv_head: int = 2
    ctx: int = 1024
    rope_theta: float = 10000.0
    # tabular embedding widths; concat -> linear projection to d_model
    d_emb_trade: int = 384
    d_emb_ctx: int = 32          # each of liquidity / venue / level
    dropout: float = 0.0
    tie_embeddings: bool = False

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        dt = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.to(dt)) * self.weight


def build_rope(head_dim: int, ctx: int, theta: float, device=None):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(ctx, device=device).float()
    f = torch.outer(t, inv)                       # (ctx, head_dim/2)
    return torch.cos(f), torch.sin(f)


def apply_rope(x, cos, sin):
    # x: (B, H, T, D). Rotate pairs (even, odd) — the Llama/GPT-NeoX interleaving.
    B, H, T, D = x.shape
    x = x.view(B, H, T, D // 2, 2)
    x1, x2 = x[..., 0], x[..., 1]
    c = cos[:T].view(1, 1, T, D // 2)
    s = sin[:T].view(1, 1, T, D // 2)
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).view(B, H, T, D)


class Attention(nn.Module):
    """Grouped-query attention: n_head query heads share n_kv_head key/value heads."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.nh, self.nkv, self.hd = cfg.n_head, cfg.n_kv_head, cfg.head_dim
        assert self.nh % self.nkv == 0, "n_head must be divisible by n_kv_head"
        self.rep = self.nh // self.nkv
        self.wq = nn.Linear(cfg.d_model, self.nh * self.hd, bias=False)
        self.wk = nn.Linear(cfg.d_model, self.nkv * self.hd, bias=False)
        self.wv = nn.Linear(cfg.d_model, self.nkv * self.hd, bias=False)
        self.wo = nn.Linear(self.nh * self.hd, cfg.d_model, bias=False)

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.nh, self.hd).transpose(1, 2)
        k = self.wk(x).view(B, T, self.nkv, self.hd).transpose(1, 2)
        v = self.wv(x).view(B, T, self.nkv, self.hd).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if self.rep > 1:
            k = k.repeat_interleave(self.rep, dim=1)
            v = v.repeat_interleave(self.rep, dim=1)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.wo(o.transpose(1, 2).contiguous().view(B, T, self.nh * self.hd))


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.attn_norm(x), cos, sin)
        return x + self.ffn(self.ffn_norm(x))


class TabularEmbedding(nn.Module):
    """METHODS.md §3: one table per input field, concatenate, project to d_model."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.e_trade = nn.Embedding(cfg.vocab_size, cfg.d_emb_trade)
        self.e_liq = nn.Embedding(cfg.n_liquidity, cfg.d_emb_ctx)
        self.e_venue = nn.Embedding(cfg.n_venue, cfg.d_emb_ctx)
        self.e_level = nn.Embedding(cfg.n_level, cfg.d_emb_ctx)
        self.proj = nn.Linear(cfg.d_emb_trade + 3 * cfg.d_emb_ctx, cfg.d_model, bias=False)

    def forward(self, trade, liq, venue, level):
        return self.proj(torch.cat([self.e_trade(trade), self.e_liq(liq),
                                    self.e_venue(venue), self.e_level(level)], dim=-1))


class OrderFlowLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = TabularEmbedding(cfg)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.norm_f = RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        cos, sin = build_rope(cfg.head_dim, cfg.ctx, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init)
        # Scaled init on residual-output projections (GPT-2 / Llama convention).
        for n, p in self.named_parameters():
            if n.endswith("wo.weight") or n.endswith("w_down.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward_hidden(self, trade, liq, venue, level):
        """Everything up to and including norm_f, without projecting to vocab.

        Kept separate because materialising (B, T, 16384) logits costs 0.5 GB at
        B=8, T=1024 in fp32 — plus the same again for gradients. Callers that only
        need the loss should project inside a chunk loop (see train.batch_nll).
        """
        x = self.embed(trade, liq, venue, level)
        cos, sin = self.rope_cos, self.rope_sin
        for b in self.blocks:
            x = b(x, cos, sin)
        return self.norm_f(x)

    def forward(self, trade, liq, venue, level):
        return self.head(self.forward_hidden(trade, liq, venue, level))

    # ------------------------------------------------------------------ grouping
    def param_groups(self) -> dict[str, list[str]]:
        """The single definition of what counts as `interface` vs `body`.

        A2 (METHODS.md §3) trains the embedding tables and the output head while
        freezing the transformer body. Everything ambiguous is resolved here, once:

          interface : the four embedding tables, the tabular projection, the head
          body      : blocks (attention, FFN, and their RMSNorm affines) + norm_f

        See the module docstring for why norm_f is body. Week-5 `adapt.py` must
        read this rather than re-deriving the split by name matching.
        """
        interface, body = [], []
        for n, _ in self.named_parameters():
            (interface if (n.startswith("embed.") or n.startswith("head.")) else body).append(n)
        return {"interface": interface, "body": body}

    def n_params(self, trainable_only=False) -> int:
        return sum(p.numel() for p in self.parameters()
                   if p.requires_grad or not trainable_only)

    def param_report(self) -> str:
        g = self.param_groups()
        d = dict(self.named_parameters())
        ni = sum(d[n].numel() for n in g["interface"])
        nb = sum(d[n].numel() for n in g["body"])
        lines = [f"total      {ni+nb:>12,}",
                 f"  interface{ni:>12,}  ({100*ni/(ni+nb):.1f}%)  embeddings + projection + head",
                 f"  body     {nb:>12,}  ({100*nb/(ni+nb):.1f}%)  blocks + norm_f (incl. RMSNorm affines)"]
        nrm = sum(d[n].numel() for n in g["body"] if "norm" in n)
        lines.append(f"    of which RMSNorm affines: {nrm:,} "
                     f"({100*nrm/(ni+nb):.3f}% of total) — grouped as BODY, see docstring")
        return "\n".join(lines)


def build_model(cfg: ModelConfig | None = None) -> OrderFlowLM:
    return OrderFlowLM(cfg or ModelConfig())
