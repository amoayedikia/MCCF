"""Small Transformer encoder for token sequences (Module 2, Section 2.2).

Used for the text modality of MM-IMDb (movie-plot summaries tokenised to
integer IDs). Pooling is via a learned ``[CLS]`` token prepended to the
sequence, following the standard convention.

The implementation is deliberately small and self-contained -- not a wrapper
around BERT or a similar pretrained model. The spec mentions BERT only as a
possible example; the canonical Module 2 sequence encoder is a tiny
Transformer trained from scratch, which is sufficient for benchmark datasets
of moderate vocabulary size and makes the test suite runnable without
external weight downloads.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .base import ModalityEncoder


class SequenceEncoder(ModalityEncoder):
    """Transformer encoder over integer token IDs with a learned CLS token.

    Parameters
    ----------
    vocab_size : int
        Size of the token vocabulary.
    embedding_dim : int
        Token embedding dimensionality and shared output dimensionality ``d``.
    num_layers : int
        Number of Transformer encoder layers.
    num_heads : int
        Number of attention heads per layer. Must divide ``embedding_dim``.
    max_length : int
        Maximum supported sequence length (excluding the CLS token).
    modality_name : str
        Identifier (typically ``"text"``).
    dim_feedforward : int, optional
        Feedforward layer width inside each Transformer block. Defaults to
        ``4 * embedding_dim``.
    dropout : float, default 0.1
        Dropout probability used inside the Transformer blocks and on
        position/token embeddings.
    pad_token_id : int, default 0
        Token ID treated as padding; positions equal to this ID are excluded
        from attention via the key-padding mask.
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        num_layers: int,
        num_heads: int,
        max_length: int,
        modality_name: str,
        dim_feedforward: int | None = None,
        dropout: float = 0.1,
        pad_token_id: int = 0,
    ) -> None:
        super().__init__(embedding_dim=embedding_dim, modality_name=modality_name)
        if embedding_dim % num_heads != 0:
            raise ValueError(
                f"embedding_dim ({embedding_dim}) must be divisible by "
                f"num_heads ({num_heads})"
            )
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}")
        if max_length <= 0:
            raise ValueError(f"max_length must be positive, got {max_length}")
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout!r}")

        self.vocab_size = int(vocab_size)
        self.max_length = int(max_length)
        self.pad_token_id = int(pad_token_id)

        if dim_feedforward is None:
            dim_feedforward = 4 * embedding_dim

        # Token + positional embeddings. The position embedding covers
        # max_length + 1 to leave room for the prepended CLS slot.
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
        self.position_embedding = nn.Embedding(max_length + 1, embedding_dim)
        # Learned CLS token (1, 1, d) broadcast across the batch.
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embedding_dim))

        self.embedding_dropout = nn.Dropout(dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,  # pre-norm for training stability
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )
        self.final_norm = nn.LayerNorm(embedding_dim)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        # Truncated-normal-ish init for embeddings and CLS token.
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.cls_token, mean=0.0, std=0.02)
        # Zero out the pad-token embedding so padded positions contribute
        # nothing to the unmasked computation.
        with torch.no_grad():
            self.token_embedding.weight[self.pad_token_id].zero_()

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 2:
            raise ValueError(
                f"SequenceEncoder('{self.modality_name}') expects input shape "
                f"(B, L), got {tuple(x.shape)}"
            )
        if x.dtype not in (torch.long, torch.int32, torch.int64):
            raise TypeError(
                f"SequenceEncoder('{self.modality_name}') expects integer "
                f"token IDs, got dtype {x.dtype}"
            )
        B, L = x.shape
        if L > self.max_length:
            raise ValueError(
                f"Input sequence length {L} exceeds max_length "
                f"{self.max_length}"
            )

        # Token embeddings: (B, L, d).
        tok = self.token_embedding(x.long())
        # CLS token: (B, 1, d).
        cls = self.cls_token.expand(B, -1, -1)
        seq = torch.cat([cls, tok], dim=1)  # (B, 1 + L, d)

        # Positional embeddings indexed 0..L (inclusive).
        positions = torch.arange(L + 1, device=x.device)
        seq = seq + self.position_embedding(positions).unsqueeze(0)
        seq = self.embedding_dropout(seq)

        # Key-padding mask: True at positions that should be ignored.
        # The CLS slot is always attended to (False).
        pad_mask = x == self.pad_token_id  # (B, L)
        cls_mask = torch.zeros(B, 1, dtype=torch.bool, device=x.device)
        key_padding_mask = torch.cat([cls_mask, pad_mask], dim=1)

        # If a sample's tokens are all padding, the transformer would attend
        # to nothing and produce NaN. Such samples are always going to be
        # gated to zero anyway (presence=False at the call site), but to
        # keep _encode well-defined in isolation we open the CLS slot for
        # them by forcing the row's mask to all-False before passing in.
        all_pad = key_padding_mask.all(dim=1)
        if all_pad.any():
            key_padding_mask = key_padding_mask.clone()
            key_padding_mask[all_pad] = False

        out = self.transformer(seq, src_key_padding_mask=key_padding_mask)
        cls_out = out[:, 0, :]  # (B, d) -- the CLS slot
        return self.final_norm(cls_out)
