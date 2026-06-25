"""Validation tests for Module 1 (data and masking utilities).

These eight tests correspond directly to the validation criteria listed
in Section 1.6 of ``MCCF_Module_Specifications.md``.  The tests that
need a populated dataset run against the built-in ``SyntheticLoader``,
since the real datasets (MM-IMDb, CMU-MOSEI, IEMOCAP, AVMNIST) require preprocessed
``.npy`` files that are not bundled with the source.

Run with::

    pytest tests/test_module1.py -v

or::

    python -m unittest tests.test_module1

The tests in this file use only the standard library plus
``pytest``/``unittest`` and ``numpy``/``torch``.
"""

from __future__ import annotations

import math
from typing import Dict

import numpy as np
import pytest
import torch

from mccf.data import MaskSampler, MultiModalDataset, enumerate_subsets


# ---------------------------------------------------------------------------
# Shared synthetic dataset fixture
# ---------------------------------------------------------------------------


def _make_synthetic(split: str, *, num_samples=None, M: int = 4, K: int = 3, d: int = 32):
    config = {
        "num_modalities": M,
        "num_classes": K,
        "modality_dim": d,
        "presence_mode": "random",
        "seed": 1234,
        "num_samples": num_samples or {"train": 200, "calibration": 1500, "test": 500},
    }
    return MultiModalDataset(name="synthetic", split=split, config=config)


# ===========================================================================
# Test 1 -- shape consistency
# ===========================================================================


def test_1_shape_consistency():
    """Every sample matches its declared modality shapes and label shape."""
    for split in ("train", "calibration", "test"):
        ds = _make_synthetic(split)
        assert ds.num_modalities == 4
        assert ds.num_classes == 3
        for idx in range(len(ds)):
            sample = ds[idx]
            assert set(sample) == {"modalities", "presence_mask", "label"}
            mask = sample["presence_mask"]
            assert mask.shape == (ds.num_modalities,)
            assert mask.dtype == torch.bool
            assert sample["label"].shape == ()
            assert sample["label"].dtype == torch.long
            for name in ds.modality_names:
                assert sample["modalities"][name].shape == ds.modality_shapes[name]


# ===========================================================================
# Test 2 -- absent-modality zeroing
# ===========================================================================


def test_2_absent_modality_zeroing():
    """A False entry in the presence mask implies a zero tensor."""
    for split in ("train", "calibration", "test"):
        ds = _make_synthetic(split)
        any_absent_seen = False
        for idx in range(len(ds)):
            sample = ds[idx]
            mask = sample["presence_mask"]
            for m, name in enumerate(ds.modality_names):
                if not bool(mask[m].item()):
                    any_absent_seen = True
                    assert torch.all(sample["modalities"][name] == 0), (
                        f"Modality {name!r} marked absent but tensor is non-zero "
                        f"for sample {idx} in split {split!r}."
                    )
        # The presence_mode='random' setting guarantees we see at least
        # one absent modality across the whole split.
        assert any_absent_seen, "Expected at least one absent modality in random mode."


# ===========================================================================
# Test 3 -- no all-zero presence masks
# ===========================================================================


def test_3_no_all_zero_masks():
    """No sample has an all-zero presence mask."""
    for split in ("train", "calibration", "test"):
        ds = _make_synthetic(split)
        for idx in range(len(ds)):
            sample = ds[idx]
            assert sample["presence_mask"].any(), (
                f"Sample {idx} in split {split!r} has an all-zero presence mask."
            )


# ===========================================================================
# Test 4 -- mask sampler distribution (Bernoulli)
# ===========================================================================


def test_4_mask_sampler_distribution_bernoulli():
    """Bernoulli sampling respects marginals and post-rejection distribution."""
    M = 4
    p_mod = 0.5
    n_draws = 100_000
    sampler = MaskSampler(M=M, p_mod=p_mod)

    masks = sampler.sample(n_draws, mode="bernoulli")
    assert masks.shape == (n_draws, M)
    assert masks.dtype == torch.bool

    # (i) No all-zero rows.
    assert masks.any(dim=1).all(), "Found at least one all-zero mask in Bernoulli output."

    # (ii) Marginal probability of each modality being present, after
    # all-zero rejection, is well-defined: P(s_m = 1 | not all zero)
    # = P(s_m = 1) / (1 - (p_mod ** M))
    # = (1 - p_mod) / (1 - p_mod ** M).
    expected_marginal = (1 - p_mod) / (1 - p_mod**M)
    empirical_marginals = masks.float().mean(dim=0).numpy()
    for m in range(M):
        assert abs(empirical_marginals[m] - expected_marginal) < 0.01, (
            f"Marginal for modality {m} is {empirical_marginals[m]:.4f}, "
            f"expected ~{expected_marginal:.4f}."
        )

    # (iii) Compare empirical distribution over the 15 non-empty subsets
    # against the theoretical post-rejection distribution
    #   P(s = u | s != 0) = P(s = u) / (1 - p_mod ** M)
    # where P(s = u) = prod_m ((1-p_mod) ** u_m * p_mod ** (1-u_m)).
    # KS-style distance is the max absolute deviation per subset.
    subsets = enumerate_subsets(M)
    subsets_int = [
        int(sum(int(bit.item()) << j for j, bit in enumerate(s))) for s in subsets
    ]
    mask_ints = (
        masks.int() * torch.tensor([1 << j for j in range(M)])
    ).sum(dim=1).numpy()

    p_norm = 1.0 - p_mod**M
    theoretical: Dict[int, float] = {}
    for s_int, s in zip(subsets_int, subsets):
        present = int(s.sum().item())
        absent = M - present
        prob = ((1 - p_mod) ** present) * (p_mod**absent) / p_norm
        theoretical[s_int] = prob

    empirical: Dict[int, float] = {s_int: 0.0 for s_int in subsets_int}
    unique, counts = np.unique(mask_ints, return_counts=True)
    for u, c in zip(unique.tolist(), counts.tolist()):
        empirical[int(u)] = float(c) / n_draws

    max_dev = max(
        abs(empirical[s_int] - theoretical[s_int]) for s_int in subsets_int
    )
    assert max_dev < 0.01, (
        f"Empirical distribution over subsets deviates from theoretical "
        f"by {max_dev:.4f}, exceeding KS bound 0.01."
    )


# ===========================================================================
# Test 5 -- stratified mask sampler
# ===========================================================================


def test_5_stratified_mask_sampler():
    """Stratified mode produces an exactly balanced batch."""
    M = 4
    sampler = MaskSampler(M=M, p_mod=0.5)
    batch_size = 15 * 1000  # 15 non-empty subsets, 1000 each.
    masks = sampler.sample(batch_size, mode="stratified")
    assert masks.shape == (batch_size, M)

    # Count occurrences of each subset.
    subsets = enumerate_subsets(M)
    weights = torch.tensor([1 << j for j in range(M)])
    mask_ints = (masks.int() * weights).sum(dim=1)
    unique, counts = torch.unique(mask_ints, return_counts=True)
    assert unique.numel() == len(subsets) == 15
    assert torch.all(counts == 1000), (
        f"Counts per subset were {counts.tolist()}, expected all equal to 1000."
    )


# ===========================================================================
# Test 6 -- subset enumeration
# ===========================================================================


def test_6_subset_enumeration():
    """enumerate_subsets(4) returns the 15 non-empty masks in lex order."""
    subsets = enumerate_subsets(4)
    assert len(subsets) == 15
    # No two equal.
    seen = set()
    for s in subsets:
        key = tuple(s.tolist())
        assert key not in seen, "Duplicate subset found."
        seen.add(key)
    # None all-zero.
    for s in subsets:
        assert s.any(), "All-zero subset present in enumeration."
    # Integer representations form the sequence 1..15.
    weights = torch.tensor([1 << j for j in range(4)])
    ints = [int((s.int() * weights).sum().item()) for s in subsets]
    assert ints == list(range(1, 16)), (
        f"Integer representations are {ints}, expected 1..15."
    )


# ===========================================================================
# Test 7 -- label range
# ===========================================================================


def test_7_label_range():
    """All labels lie in [0, num_classes)."""
    for split in ("train", "calibration", "test"):
        ds = _make_synthetic(split)
        K = ds.num_classes
        for idx in range(len(ds)):
            sample = ds[idx]
            val = int(sample["label"].item())
            assert 0 <= val < K, (
                f"Sample {idx} in split {split!r} has label {val}, "
                f"outside [0, {K})."
            )


# ===========================================================================
# Test 8 -- calibration split size for Mondrian quantile estimation
# ===========================================================================


def test_8_calibration_split_size():
    """Calibration set is large enough for per-subset quantile estimation.

    The minimum sizes specified in the spec are:
      M = 2  ->  300
      M = 3  ->  700
      M = 4  ->  1500
    so that, under stratified sampling, each of the (2**M - 1) non-empty
    subsets receives at least 100 calibration samples in expectation.
    """
    minima = {2: 300, 3: 700, 4: 1500}
    for M, minimum in minima.items():
        ds = _make_synthetic(
            "calibration",
            num_samples={"train": 50, "calibration": minimum, "test": 50},
            M=M,
        )
        assert len(ds) >= minimum, (
            f"For M = {M}, calibration split has {len(ds)} samples, "
            f"below the minimum {minimum}."
        )

        # Sanity check: under stratified sampling, expected per-subset
        # count is len(ds) / (2**M - 1) and must be >= 100.
        expected_per_subset = len(ds) / (2**M - 1)
        assert expected_per_subset >= 100, (
            f"Expected per-subset calibration size {expected_per_subset:.1f} "
            f"< 100 for M = {M}."
        )


# ---------------------------------------------------------------------------
# Additional unit tests (not from spec, but useful)
# ---------------------------------------------------------------------------


def test_additional_construction_errors():
    """Constructor rejects malformed arguments."""
    with pytest.raises(ValueError):
        MaskSampler(M=0, p_mod=0.5)
    with pytest.raises(ValueError):
        MaskSampler(M=4, p_mod=1.0)
    with pytest.raises(ValueError):
        MaskSampler(M=4, p_mod=-0.1)
    with pytest.raises(ValueError):
        enumerate_subsets(0)


def test_additional_loader_dispatch():
    """Unknown dataset names raise ValueError."""
    with pytest.raises(ValueError):
        MultiModalDataset(name="not_a_dataset", split="train", config={})


def test_additional_split_dispatch():
    """Unknown splits raise ValueError."""
    with pytest.raises(ValueError):
        MultiModalDataset(
            name="synthetic",
            split="not_a_split",
            config={"num_modalities": 2, "num_classes": 2, "num_samples": {"train": 4}},
        )


def test_additional_device_placement():
    """MaskSampler honours the device argument when CUDA is unavailable."""
    sampler = MaskSampler(M=3, p_mod=0.3)
    out_cpu = sampler.sample(8, device="cpu", mode="bernoulli")
    assert out_cpu.device.type == "cpu"
    out_strat = sampler.sample(8, device="cpu", mode="stratified")
    assert out_strat.device.type == "cpu"


def test_additional_marginal_bias_documented():
    """Marginal post-rejection probability is strictly above 1 - p_mod for p_mod > 0."""
    M = 4
    p_mod = 0.7
    sampler = MaskSampler(M=M, p_mod=p_mod)
    masks = sampler.sample(50_000, mode="bernoulli")
    empirical = masks.float().mean(dim=0).numpy()
    pre_rejection = 1 - p_mod
    # Post-rejection is strictly higher for any p_mod > 0.
    for m in range(M):
        assert empirical[m] > pre_rejection
