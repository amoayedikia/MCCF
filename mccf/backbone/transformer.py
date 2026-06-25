"""Pre-Norm Transformer block built on ``MaskedMultiHeadAttention``."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from .attention import MaskedMultiHeadAttention


class TransformerBlock(nn.Module):
    """A single pre-norm Transformer block.

    The pre-norm variant places ``LayerNorm`` before each sub-block (attention
    and MLP) and adds the residual after.  This is the convention used in the
    original MBT paper (Nagrani et al., 2021) and most modern Transformer
    architectures.
    """

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.attn = MaskedMultiHeadAttention(
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            dropout=dropout,
            bias=True,
        )
        self.norm2 = nn.LayerNorm(embedding_dim)
        hidden_dim = int(round(mlp_ratio * embedding_dim))
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        allow_mask: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        h, attn = self.attn(self.norm1(x), allow_mask=allow_mask, return_attn=return_attn)
        x = x + h
        x = x + self.mlp(self.norm2(x))
        return x, attn
