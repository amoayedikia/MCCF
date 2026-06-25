"""Abstract base class for modality encoders (Module 2, Section 2.2).

The base class defines the common interface and the absent-modality zeroing
invariant (Section 2.4). Concrete subclasses must call ``self._gate(h, present)``
on the embedding before returning it so that rows with ``present[b] = False``
are exactly zero, regardless of what the network would have produced from the
zero-filled input.
"""

from __future__ import annotations

from abc import abstractmethod

import torch
from torch import nn


class ModalityEncoder(nn.Module):
    """Abstract subclass of ``nn.Module`` for per-modality encoders.

    Subclasses implement ``_encode(x)`` which returns a ``(B, embedding_dim)``
    tensor. The public ``forward(x, present)`` method handles the absent-
    modality zeroing invariant and is shared across all subclasses.

    Attributes
    ----------
    embedding_dim : int
        The output dimensionality (read-only after construction).
    modality_name : str
        A short identifier such as ``"image"``, ``"text"``, ``"audio"``
        (read-only after construction).
    """

    def __init__(self, embedding_dim: int, modality_name: str) -> None:
        super().__init__()
        if not isinstance(embedding_dim, int) or embedding_dim <= 0:
            raise ValueError(
                f"embedding_dim must be a positive int, got {embedding_dim!r}"
            )
        if not isinstance(modality_name, str) or not modality_name:
            raise ValueError(
                f"modality_name must be a non-empty str, got {modality_name!r}"
            )
        # Stored as protected attributes; exposed via read-only properties.
        self._embedding_dim = embedding_dim
        self._modality_name = modality_name

    # ------------------------------------------------------------------ #
    # Read-only properties                                                #
    # ------------------------------------------------------------------ #
    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    @property
    def modality_name(self) -> str:
        return self._modality_name

    # ------------------------------------------------------------------ #
    # Interface                                                           #
    # ------------------------------------------------------------------ #
    @abstractmethod
    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the un-gated embedding of shape ``(B, embedding_dim)``.

        Subclasses must override this. The returned tensor is multiplied by
        the presence mask inside :meth:`forward`.
        """

    def forward(
        self,
        x: torch.Tensor,
        present: torch.Tensor,
    ) -> torch.Tensor:
        """Encode a batch and gate by the presence indicator.

        Parameters
        ----------
        x : Tensor of shape ``(B, *input_shape)``
            The raw input for this modality.
        present : ``torch.bool`` tensor of shape ``(B,)``
            ``True`` where this modality is available for the corresponding
            sample, ``False`` otherwise.

        Returns
        -------
        Tensor of shape ``(B, embedding_dim)``. Rows where ``present[b] =
        False`` are guaranteed to be exactly zero.
        """
        if present.dtype != torch.bool:
            raise TypeError(
                f"present must be torch.bool, got {present.dtype}"
            )
        if present.dim() != 1 or present.shape[0] != x.shape[0]:
            raise ValueError(
                f"present must have shape (B,) matching x; "
                f"got present.shape={tuple(present.shape)}, "
                f"x.shape={tuple(x.shape)}"
            )
        h = self._encode(x)
        return self._gate(h, present)

    # ------------------------------------------------------------------ #
    # Helpers                                                             #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _gate(h: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        """Multiply the embedding by the presence indicator.

        This is the explicit absent-modality zeroing operation required by
        Section 2.4. The multiplication uses ``present.to(h.dtype)`` so that
        gradients flow normally for the present rows; ``False`` entries
        become hard zeros (no gradient contribution from this operation,
        but earlier-layer activations of the absent rows still receive a
        zero gradient through the chain rule, which is the desired
        behaviour).
        """
        # (B,) -> (B, 1) to broadcast over the embedding dim.
        gate = present.to(h.dtype).unsqueeze(-1)
        return h * gate
