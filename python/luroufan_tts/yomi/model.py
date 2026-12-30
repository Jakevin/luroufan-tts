"""PyTorch definition of `luroufan-yomi` matching `crates/yomi/src/model.rs` bit-for-bit."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class LuroufanYomiConfig:
    vocab_size: int
    syl_vocab_size: int
    emb_dim: int = 64
    d_model: int = 192
    layers: int = 4
    ff_dim: int = 384
    heads: int = 4
    max_chars: int = 64
    layer_norm_eps: float = 1e-5
    rope_base: float = 10000.0
    dropout: float = 0.1

    def to_dict(self) -> dict:
        return asdict(self)


def apply_rope(x: torch.Tensor, rope_base: float = 10000.0) -> torch.Tensor:
    """Apply rotary position embeddings matching Rust `apply_rope` (split-half rotation).

    x: [B, H, T, dh]
    """
    _, _, t, dh = x.shape
    half = dh // 2
    pos = torch.arange(t, device=x.device, dtype=torch.float32)
    idx = torch.arange(half, device=x.device, dtype=torch.float32)
    freqs = 1.0 / (rope_base ** (2.0 * idx / float(dh)))
    angles = pos[:, None] * freqs[None, :]
    cos = torch.cos(angles).to(x.dtype)[None, None, :, :]
    sin = torch.sin(angles).to(x.dtype)[None, None, :, :]
    x0 = x[..., :half]
    x1 = x[..., half:]
    return torch.cat([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1)


class RoPEBlock(nn.Module):
    def __init__(self, cfg: LuroufanYomiConfig) -> None:
        super().__init__()
        self.heads = cfg.heads
        self.d_model = cfg.d_model
        self.dh = cfg.d_model // cfg.heads
        self.rope_base = cfg.rope_base

        self.norm1 = nn.LayerNorm(cfg.d_model, eps=cfg.layer_norm_eps)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.out = nn.Linear(cfg.d_model, cfg.d_model)
        self.norm2 = nn.LayerNorm(cfg.d_model, eps=cfg.layer_norm_eps)
        self.ff1 = nn.Linear(cfg.d_model, cfg.ff_dim)
        self.ff2 = nn.Linear(cfg.ff_dim, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, t, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(b, t, self.heads, self.dh).transpose(1, 2)
        k = k.view(b, t, self.heads, self.dh).transpose(1, 2)
        v = v.view(b, t, self.heads, self.dh).transpose(1, 2)

        q = apply_rope(q, self.rope_base)
        k = apply_rope(k, self.rope_base)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.dh)
        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask[:, None, None, :], -1e9)
        attn = torch.softmax(scores, dim=-1)
        attn = self.drop(attn)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, t, d)
        x = x + self.drop(self.out(ctx))

        h2 = self.norm2(x)
        mid = F.gelu(self.ff1(h2), approximate="tanh")
        x = x + self.drop(self.ff2(self.drop(mid)))
        return x


class LuroufanYomi(nn.Module):
    def __init__(self, cfg: LuroufanYomiConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.emb_dim, padding_idx=0)
        self.embed_proj = nn.Linear(cfg.emb_dim, cfg.d_model, bias=False)
        self.layers = nn.ModuleList([RoPEBlock(cfg) for _ in range(cfg.layers)])
        self.final_norm = nn.LayerNorm(cfg.d_model, eps=cfg.layer_norm_eps)
        self.syl_head = nn.Linear(cfg.d_model, cfg.syl_vocab_size)
        self.tone_head = nn.Linear(cfg.d_model, 6)
        self.break_head = nn.Linear(cfg.d_model, 3)

    def forward(
        self,
        ids: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.embed_proj(self.embed(ids))
        for layer in self.layers:
            h = layer(h, key_padding_mask=key_padding_mask)
        h = self.final_norm(h)
        return self.syl_head(h), self.tone_head(h), self.break_head(h)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
