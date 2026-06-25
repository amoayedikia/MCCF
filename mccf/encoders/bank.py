"""Parallel bank of modality encoders (Module 2, Section 2.2).

The bank takes a dictionary of modality tensors (the collated output of
``MultiModalDataset.__getitem__``) and a presence mask, and returns a
single stacked tensor of shape ``(B, M, d)`` suitable for consumption by
the MBT backbone in Module 3.
"""

from __future__ import annotations

from typing import Iterable, Mapping

import torch
from torch import nn

from .base import ModalityEncoder


class MultiModalEncoderBank(nn.Module):
    """Hold one :class:`ModalityEncoder` per modality and apply them in
    parallel.

    Parameters
    ----------
    encoders : iterable of ModalityEncoder
        The encoders. The iteration order defines the canonical modality
        ordering for the output ``M``-axis; this order must match the
        ``modality_names`` attribute of the corresponding
        ``MultiModalDataset``. All encoders must share the same
        ``embedding_dim`` and have unique ``modality_name`` values.
    """

    def __init__(self, encoders: Iterable[ModalityEncoder]) -> None:
        super().__init__()
        encoder_list = list(encoders)
        if not encoder_list:
            raise ValueError("MultiModalEncoderBank requires at least one encoder")

        # Validate uniqueness and consistent embedding_dim.
        names: list[str] = []
        seen: set[str] = set()
        embedding_dim = encoder_list[0].embedding_dim
        for enc in encoder_list:
            if not isinstance(enc, ModalityEncoder):
                raise TypeError(
                    f"encoders must be ModalityEncoder instances, got "
                    f"{type(enc).__name__}"
                )
            if enc.modality_name in seen:
                raise ValueError(
                    f"duplicate modality_name '{enc.modality_name}' in bank"
                )
            if enc.embedding_dim != embedding_dim:
                raise ValueError(
                    f"all encoders must share embedding_dim; got "
                    f"{embedding_dim} for '{encoder_list[0].modality_name}' "
                    f"and {enc.embedding_dim} for '{enc.modality_name}'"
                )
            seen.add(enc.modality_name)
            names.append(enc.modality_name)

        # Register as a ModuleDict for proper parameter management; keep
        # the canonical order in self.modality_names.
        self.encoders = nn.ModuleDict(
            {enc.modality_name: enc for enc in encoder_list}
        )
        self._modality_names: tuple[str, ...] = tuple(names)
        self._embedding_dim = int(embedding_dim)

    # ------------------------------------------------------------------ #
    # Read-only properties                                                #
    # ------------------------------------------------------------------ #
    @property
    def modality_names(self) -> tuple[str, ...]:
        """Canonical ordering of modality names along the ``M``-axis."""
        return self._modality_names

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    @property
    def num_modalities(self) -> int:
        return len(self._modality_names)

    def __len__(self) -> int:
        return len(self._modality_names)

    # ------------------------------------------------------------------ #
    # Forward                                                             #
    # ------------------------------------------------------------------ #
    def forward(
        self,
        modalities: Mapping[str, torch.Tensor],
        presence_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode every modality in parallel and stack along the ``M``-axis.

        Parameters
        ----------
        modalities : dict {modality_name: Tensor}
            All ``M`` canonical modalities must be present as keys. Absent
            samples within a modality are zero-filled by the dataset; the
            presence mask drives the gating in each encoder.
        presence_mask : ``torch.bool`` tensor of shape ``(B, M)``
            Column ``m`` corresponds to ``self.modality_names[m]``.

        Returns
        -------
        Tensor of shape ``(B, M, embedding_dim)`` with per-row, per-modality
        zeroing for absent entries.
        """
        if presence_mask.dtype != torch.bool:
            raise TypeError(
                f"presence_mask must be torch.bool, got {presence_mask.dtype}"
            )
        if presence_mask.dim() != 2 or presence_mask.shape[1] != self.num_modalities:
            raise ValueError(
                f"presence_mask must have shape (B, {self.num_modalities}), "
                f"got {tuple(presence_mask.shape)}"
            )
        missing = [n for n in self._modality_names if n not in modalities]
        if missing:
            raise KeyError(
                f"missing modalities in input dict: {missing}; expected "
                f"keys {list(self._modality_names)}"
            )

        outputs: list[torch.Tensor] = []
        for m_idx, name in enumerate(self._modality_names):
            x = modalities[name]
            present = presence_mask[:, m_idx]
            outputs.append(self.encoders[name](x, present))

        # Stack to (B, M, d). Each individual output is already (B, d).
        return torch.stack(outputs, dim=1)
