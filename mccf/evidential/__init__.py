"""MCCF Module 4: Evidential Heads.

Public API.

Example
-------
>>> from mccf.evidential import EvidentialHead, MultiHeadEvidentialBank
>>> bank = MultiHeadEvidentialBank(num_modalities=4, embedding_dim=256, num_classes=3)
>>> out = bank(representations, presence_mask)
>>> out["per_modality_alpha"].shape   # (B, M, K)
>>> out["global_alpha"].shape         # (B, K)

The module exposes three lightweight utility functions for downstream use
(``dirichlet_strength``, ``vacuity``, ``mean``); they are also available as
``staticmethod`` on both classes.
"""

from .heads import (
    EvidentialHead,
    MultiHeadEvidentialBank,
    dirichlet_strength,
    vacuity,
    mean,
)

__all__ = [
    "EvidentialHead",
    "MultiHeadEvidentialBank",
    "dirichlet_strength",
    "vacuity",
    "mean",
]
