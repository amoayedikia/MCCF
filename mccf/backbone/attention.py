"""Custom multi-head attention with structured masking.

The standard ``torch.nn.MultiheadAttention`` is awkward to use here because we
need (i) per-sample attention masks (presence varies across the batch) and
(ii) the ability to inspect attention weights for validation tests 5 and 6 of
Section 3.6.  This module exposes a small ``MaskedMultiHeadAttention`` class
that supports both.

Mask convention: ``allow_mask`` is a boolean tensor of shape ``(B, T, T)``
where ``allow_mask[b, i, j] = True`` means query ``i`` is permitted to attend
to key ``j`` for sample ``b``.  Disallowed positions are filled with a large
negative number before the softmax, so they receive (effectively) zero
attention weight.

The implementation guarantees that no row of ``allow_mask`` is all-False
(otherwise the softmax over masked logits would yield NaN); the caller is
responsible for ensuring at least the diagonal is permitted, but the module
also adds a small safeguard for absent rows.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


_LARGE_NEG = -1e9


class MaskedMultiHeadAttention(nn.Module):
    """Multi-head self-attention with a per-sample boolean ``allow`` mask."""

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if embedding_dim % num_heads != 0:
            raise ValueError(
                f"embedding_dim ({embedding_dim}) must be divisible by "
                f"num_heads ({num_heads})"
            )
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        # Fused QKV projection for efficiency.
        self.qkv_proj = nn.Linear(embedding_dim, 3 * embedding_dim, bias=bias)
        self.out_proj = nn.Linear(embedding_dim, embedding_dim, bias=bias)
        self.attn_dropout = nn.Dropout(dropout)
        self.proj_dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        allow_mask: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Apply masked multi-head self-attention.

        Parameters
        ----------
        x
            Tensor of shape ``(B, T, d)``.
        allow_mask
            Optional boolean tensor of shape ``(B, T, T)`` where ``True``
            permits attention.  ``None`` permits all attention (vanilla).
        return_attn
            If True, return the attention probabilities of shape
            ``(B, H, T, T)`` along with the output.

        Returns
        -------
        Tuple of (output, attn_weights), where ``output`` has shape
        ``(B, T, d)`` and ``attn_weights`` is ``None`` unless ``return_attn``.
        """
        B, T, D = x.shape
        H = self.num_heads
        Dh = self.head_dim

        qkv = self.qkv_proj(x)  # (B, T, 3D)
        qkv = qkv.reshape(B, T, 3, H, Dh).permute(2, 0, 3, 1, 4)
        # qkv: (3, B, H, T, Dh)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Scaled dot-product scores.
        # (B, H, T, T)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        if allow_mask is not None:
            # Safeguard: ensure no row is entirely disallowed (would yield NaN).
            # We do not modify the caller's tensor; we build a safe copy.
            row_has_any = allow_mask.any(dim=-1, keepdim=True)  # (B, T, 1)
            if not bool(row_has_any.all()):
                eye = torch.eye(
                    T, dtype=torch.bool, device=allow_mask.device
                ).unsqueeze(0)
                safe_mask = torch.where(row_has_any, allow_mask, eye)
            else:
                safe_mask = allow_mask
            # Broadcast over heads: (B, 1, T, T)
            forbid = ~safe_mask.unsqueeze(1)
            scores = scores.masked_fill(forbid, _LARGE_NEG)

        attn = F.softmax(scores, dim=-1)
        attn = self.attn_dropout(attn)

        out = torch.matmul(attn, v)  # (B, H, T, Dh)
        out = out.transpose(1, 2).reshape(B, T, D)
        out = self.out_proj(out)
        out = self.proj_dropout(out)

        return out, (attn if return_attn else None)
