"""Tabular MLP encoder (Module 2, Section 2.2).

Used for any modality already represented as a fixed-length feature vector
or a short sequence of feature vectors:

* Pure tabular: demographics, biomarkers, hand-engineered descriptors.
* Sequence-of-features (T, F): pre-extracted GloVe text features
  (CMU-MOSEI), COVAREP audio features, Facet/OpenFace visual features,
  motion-capture markers (IEMOCAP). For these the constructor's
  ``time_pool`` argument selects how the time axis is reduced before the
  MLP is applied -- mean-pooling is the standard baseline in the
  multimodal sentiment literature.
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn

from .base import ModalityEncoder


class TabularEncoder(ModalityEncoder):
    """Multi-layer perceptron with GELU + LayerNorm hidden blocks.

    Architecture::

        input -> [optional time-pool] -> [Linear, LayerNorm, GELU, Dropout]_xN
              -> Linear(embedding_dim)

    Parameters
    ----------
    input_dim : int
        Number of input features fed to the first linear layer. For flat
        inputs this is the feature dimensionality; for sequence inputs
        with ``time_pool="mean"`` or ``"max"`` this is the per-timestep
        feature dimensionality; for ``time_pool="flatten"`` it is
        ``T * F``.
    embedding_dim : int
        Shared embedding dimensionality ``d``.
    hidden_dims : sequence of int
        Hidden layer widths. May be empty for a single linear projection.
    modality_name : str
        Identifier (e.g. ``"text"``, ``"audio"``, ``"visual"``).
    dropout : float, default 0.1
        Dropout probability after each hidden activation.
    time_pool : {"none", "mean", "max", "flatten"}, default "none"
        How to reduce a leading time axis when the input is 3-D ``(B, T,
        F)``. ``"none"`` requires 2-D input. ``"mean"`` and ``"max"``
        reduce over T. ``"flatten"`` concatenates T and F into a single
        ``T * F`` axis (use only with small ``T``).
    """

    def __init__(
        self,
        input_dim: int,
        embedding_dim: int,
        hidden_dims: Sequence[int],
        modality_name: str,
        dropout: float = 0.1,
        time_pool: str = "none",
    ) -> None:
        super().__init__(embedding_dim=embedding_dim, modality_name=modality_name)
        if not isinstance(input_dim, int) or input_dim <= 0:
            raise ValueError(f"input_dim must be a positive int, got {input_dim!r}")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout!r}")
        if time_pool not in {"none", "mean", "max", "flatten"}:
            raise ValueError(
                f"time_pool must be one of 'none', 'mean', 'max', 'flatten'; "
                f"got {time_pool!r}"
            )
        self.input_dim = int(input_dim)
        self.dropout_p = float(dropout)
        self.time_pool = time_pool

        layers: list[nn.Module] = []
        prev = self.input_dim
        for width in hidden_dims:
            if not isinstance(width, int) or width <= 0:
                raise ValueError(
                    f"hidden_dims entries must be positive ints, got {width!r}"
                )
            layers.append(nn.Linear(prev, width))
            layers.append(nn.LayerNorm(width))
            layers.append(nn.GELU())
            if self.dropout_p > 0.0:
                layers.append(nn.Dropout(self.dropout_p))
            prev = width
        # Final linear projection to embedding_dim (no activation).
        layers.append(nn.Linear(prev, embedding_dim))
        self.net = nn.Sequential(*layers)

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        # Reduce a leading time axis if requested.
        if x.dim() == 3:
            if self.time_pool == "mean":
                x = x.mean(dim=1)
            elif self.time_pool == "max":
                x = x.amax(dim=1)
            elif self.time_pool == "flatten":
                x = x.reshape(x.shape[0], -1)
            else:  # "none"
                raise ValueError(
                    f"TabularEncoder('{self.modality_name}') received 3-D "
                    f"input {tuple(x.shape)} but time_pool='none'. Set "
                    f"time_pool to 'mean', 'max', or 'flatten' for "
                    f"sequence-of-features inputs."
                )
        if x.dim() != 2 or x.shape[1] != self.input_dim:
            raise ValueError(
                f"TabularEncoder('{self.modality_name}') expects input shape "
                f"(B, {self.input_dim}) after time-pooling, got {tuple(x.shape)}"
            )
        return self.net(x)
