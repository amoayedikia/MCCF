"""Module 1: data and masking utilities.

Public API:

* :class:`MultiModalDataset` -- ``torch.utils.data.Dataset`` subclass that
  loads multimodal samples with a consistent ``(modalities, presence_mask,
  label)`` interface across MM-IMDb, CMU-MOSEI, IEMOCAP, AVMNIST, and a
  built-in
  synthetic dataset used for testing.
* :class:`MaskSampler` -- training-time modality-dropout mask generator,
  supporting both Bernoulli and stratified modes.
* :func:`enumerate_subsets` -- deterministic enumeration of all
  ``2**M - 1`` non-empty modality-presence masks.

The contract enforced by this module is documented in
``MCCF_Module_Specifications.md``, Section "Module 1 Specification: Data
and Masking Utilities".
"""

from mccf.data.dataset import MultiModalDataset
from mccf.data.masking import MaskSampler, enumerate_subsets

__all__ = [
    "MultiModalDataset",
    "MaskSampler",
    "enumerate_subsets",
]
