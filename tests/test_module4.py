"""Validation tests for Module 4 (EvidentialHead, MultiHeadEvidentialBank).

One test per item in Section 4.6 of ``MCCF_Module_Specifications.md``.
Run with ``pytest -q tests/test_module4.py`` from the repository root.
"""

from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mccf.evidential import (
    EvidentialHead,
    MultiHeadEvidentialBank,
    dirichlet_strength,
    vacuity,
    mean,
)


def _seed(seed: int = 0) -> None:
    torch.manual_seed(seed)


# --------------------------------------------------------------- Test 1


def test_1_output_positivity():
    """Test 1: For random inputs of shape (8, d), all entries of alpha are > 0."""
    _seed(0)
    head = EvidentialHead(embedding_dim=16, num_classes=3)
    h = torch.randn(8, 16)
    alpha = head(h)
    assert alpha.shape == (8, 3)
    assert torch.all(alpha > 0), "alpha must be strictly positive"


# --------------------------------------------------------------- Test 2


def test_2_vacuous_from_zero_input():
    """Test 2: With h=zeros and present=None, alpha is exactly ones(8, K)."""
    _seed(1)
    K = 5
    head = EvidentialHead(embedding_dim=16, num_classes=K)
    h = torch.zeros(8, 16)
    alpha = head(h, present=None)
    assert torch.all(alpha == 1.0), (
        "zero input must produce exactly ones (bias-free linear required)"
    )
    assert alpha.shape == (8, K)


# --------------------------------------------------------------- Test 3


def test_3_vacuous_from_gated_absent_samples():
    """Test 3: With random inputs and present=[T,T,F,F,T,T,F,T], rows 2,3,6
    are exactly ones(K) and rows 0,1,4,5,7 are not all ones."""
    _seed(2)
    K = 4
    head = EvidentialHead(embedding_dim=16, num_classes=K)
    h = torch.randn(8, 16)
    # Make sure the present rows have non-zero pre-activation by scaling up:
    # with random init the linear output might be near zero in places.
    h = h * 3.0
    present = torch.tensor([True, True, False, False, True, True, False, True])
    alpha = head(h, present=present)
    absent_idx = [2, 3, 6]
    present_idx = [0, 1, 4, 5, 7]
    for i in absent_idx:
        assert torch.all(alpha[i] == 1.0), f"row {i} (absent) is not all ones"
    for i in present_idx:
        assert not torch.all(alpha[i] == 1.0), (
            f"row {i} (present) is unexpectedly all ones — re-run if the "
            f"linear output happens to be all non-positive (very rare with "
            f"d=16 and random init)"
        )


# --------------------------------------------------------------- Test 4


def test_4_dirichlet_strength_of_ones():
    """Test 4: dirichlet_strength(ones(B, K)) equals K * ones(B, 1)."""
    B, K = 6, 4
    a = torch.ones(B, K)
    S = dirichlet_strength(a)
    assert S.shape == (B, 1)
    assert torch.all(S == float(K))
    # Also accessible as a staticmethod on the classes.
    assert torch.all(EvidentialHead.dirichlet_strength(a) == float(K))
    assert torch.all(MultiHeadEvidentialBank.dirichlet_strength(a) == float(K))


# --------------------------------------------------------------- Test 5


def test_5_vacuity_of_ones():
    """Test 5: vacuity(ones(B, K), K) equals ones(B, 1)."""
    B, K = 6, 4
    a = torch.ones(B, K)
    u = vacuity(a, K)
    assert u.shape == (B, 1)
    assert torch.all(u == 1.0)
    # Bounds: u in (0, 1].
    a2 = torch.full((B, K), 10.0)
    u2 = vacuity(a2, K)
    assert torch.all((u2 > 0) & (u2 <= 1.0))


# --------------------------------------------------------------- Test 6


def test_6_mean_of_ones():
    """Test 6: mean(ones(B, K)) equals ones(B, K) / K (uniform predicted prob)."""
    B, K = 6, 5
    a = torch.ones(B, K)
    pi = mean(a)
    assert pi.shape == (B, K)
    expected = torch.ones(B, K) / K
    assert torch.allclose(pi, expected)


# --------------------------------------------------------------- Test 7


def test_7_no_bias_in_linear_layer():
    """Test 7: EvidentialHead.linear has no bias parameter."""
    head = EvidentialHead(embedding_dim=8, num_classes=3)
    assert head.linear.bias is None, (
        "EvidentialHead.linear must have bias=False so zero input -> alpha=1"
    )
    # Also check the bank's heads.
    bank = MultiHeadEvidentialBank(num_modalities=2, embedding_dim=8, num_classes=3)
    for m, head in enumerate(bank.modality_heads):
        assert head.linear.bias is None, f"modality head {m} has a bias term"
    assert bank.global_head.linear.bias is None, "global head has a bias term"


# --------------------------------------------------------------- Test 8


def test_8_gradient_flow():
    """Test 8: gradients w.r.t. h are non-zero for present samples and exactly
    zero for absent samples (due to the explicit override)."""
    _seed(7)
    head = EvidentialHead(embedding_dim=12, num_classes=3)
    # Initialise the linear weight to a positive constant and use positive
    # inputs so that ReLU(W h) is provably positive for every present row.
    # This removes the random chance that a row has all non-positive
    # pre-activation, which is a property of the random init rather than
    # of the module under test.
    with torch.no_grad():
        head.linear.weight.fill_(0.1)
    h = (torch.rand(6, 12) + 0.1).requires_grad_(True)   # all entries > 0
    present = torch.tensor([True, True, False, True, False, True])
    alpha = head(h, present=present)
    loss = alpha.sum()
    loss.backward()
    assert h.grad is not None
    g = h.grad
    for b in range(6):
        if present[b]:
            assert g[b].abs().sum() > 0, f"present row {b} has zero gradient"
        else:
            assert torch.all(g[b] == 0.0), (
                f"absent row {b} received non-zero gradient: "
                f"max abs {g[b].abs().max().item():.3e}"
            )


# --------------------------------------------------------------- Test 9


def test_9_bank_shape_consistency():
    """Test 9: bank with M=4, K=3, d=256, batch 8 produces documented shapes."""
    _seed(9)
    M, K, d, B = 4, 3, 256, 8
    bank = MultiHeadEvidentialBank(num_modalities=M, embedding_dim=d, num_classes=K)
    representations = {
        "per_modality": torch.randn(B, M, d),
        "global": torch.randn(B, d),
    }
    presence_mask = torch.ones(B, M, dtype=torch.bool)
    out = bank(representations, presence_mask)
    assert out["per_modality_alpha"].shape == (B, M, K)
    assert out["global_alpha"].shape == (B, K)
    assert torch.all(out["per_modality_alpha"] > 0)
    assert torch.all(out["global_alpha"] > 0)


# ----------------------------------------------------- bonus integration test


def test_bank_absent_modality_invariant():
    """Bonus: per-modality alphas for absent modalities are exactly ones(K).

    We only assert the deterministic direction (absent -> exactly ones).
    The converse (present -> not all-ones) is *almost surely* true with
    random initialisation but can fail by chance if ReLU(W h) happens to
    be all-zero, so it is not a sound invariant to test."""
    _seed(10)
    M, K, d, B = 3, 4, 32, 5
    bank = MultiHeadEvidentialBank(num_modalities=M, embedding_dim=d, num_classes=K)
    representations = {
        "per_modality": torch.randn(B, M, d) * 3.0,
        "global": torch.randn(B, d) * 3.0,
    }
    presence_mask = torch.tensor(
        [
            [True, True, True],
            [True, False, True],
            [False, True, False],
            [False, False, True],
            [True, True, False],
        ]
    )
    out = bank(representations, presence_mask)
    pma = out["per_modality_alpha"]
    for b in range(B):
        for m in range(M):
            if not presence_mask[b, m]:
                assert torch.all(pma[b, m] == 1.0), (
                    f"(b={b}, m={m}) absent sample is not all-ones"
                )


def test_integration_with_backbone_output_format():
    """Bonus: confirm the bank consumes Module 3's BottleneckTransformer
    output without adapter code."""
    from mccf.backbone import BottleneckTransformer
    _seed(11)
    M, K, d, B = 3, 3, 32, 4
    mbt = BottleneckTransformer(
        num_modalities=M, embedding_dim=d, num_layers=4,
        fusion_start_layer=3, num_bottleneck_tokens=2, num_heads=4,
    )
    bank = MultiHeadEvidentialBank(num_modalities=M, embedding_dim=d, num_classes=K)
    emb = torch.randn(B, M, d)
    mask = torch.tensor([[True, True, True],
                         [True, False, True],
                         [False, True, True],
                         [True, True, False]])
    emb = emb * mask.unsqueeze(-1).float()
    repr_dict = mbt(emb, mask)
    out = bank(repr_dict, mask)
    assert out["per_modality_alpha"].shape == (B, M, K)
    assert out["global_alpha"].shape == (B, K)
    # End-to-end gradient pathway is intact.
    out["per_modality_alpha"].sum().backward()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
