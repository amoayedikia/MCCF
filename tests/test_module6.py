"""Tests for MCCF Module 6 — Loss Functions.

Implements all 10 validation tests from §6.6 of the specification,
plus a small set of additional sanity checks.

Run with::

    PYTHONPATH=. python -m pytest tests/test_module6.py -v
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from mccf.loss import (
    TotalLoss,
    aux_reconstruction_loss,
    conftr_set_size_penalty,
    edl_loss,
    kl_to_uniform,
)
from mccf.loss.losses import _set_size_at_threshold


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _seed(seed: int = 0) -> None:
    torch.manual_seed(seed)


# ===========================================================================
# §6.6 Tests
# ===========================================================================


# -----------------------------------------------------------
# Test 1 — EDL loss with confident-correct prediction is small
# -----------------------------------------------------------


@pytest.mark.parametrize("K", [3, 5, 10])
def test_01_edl_correct_prediction_is_small(K: int) -> None:
    """alpha = K * e_y + 1 with large K -> EDL ≈ 0."""
    B = 8
    labels = torch.arange(B) % K
    e_y = torch.nn.functional.one_hot(labels, num_classes=K).float()
    large = 500.0
    alpha = large * e_y + 1.0  # (B, K) — huge evidence on the correct class

    loss = edl_loss(alpha, labels, num_classes=K)

    # With α_y = large + 1, α_k = 1 (k ≠ y):
    #   S = large + K, π_y ≈ 1, π_k ≈ 0
    #   so (y - π)² ≈ 0 and the variance term is O(1/S).
    assert loss.item() < 1e-2, f"EDL loss should be ≈ 0 for confident correct, got {loss.item()}"


# -----------------------------------------------------------
# Test 2 — EDL loss with uniform Dirichlet matches closed form
# -----------------------------------------------------------


@pytest.mark.parametrize("K", [2, 3, 5, 7])
def test_02_edl_vacuous_matches_closed_form(K: int) -> None:
    """For α = 1, the per-sample EDL loss is (K-1)(K+2) / (K(K+1)).

    Derivation (sum over k of [(y_k - π_k)² + π_k(1-π_k)/(S+1)] with
    π_k = 1/K and S = K) gives:
        (1-1/K)² + (K-1)/K² + (1-1/K)/(K+1)
      = (K-1)/K + (K-1)/(K(K+1))
      = (K-1)(K+2) / (K(K+1)).

    The spec's §6.6 Test 2 quotes (1-1/K)² + (1/K)(1-1/K)/(K+1) "per sample"
    — this is the correct-class-only contribution and is approximately
    correct only in the K → ∞ limit. The full closed form (verified here)
    is the analytical value the implementation must match.
    """
    B = 4
    alpha = torch.ones(B, K)
    labels = torch.zeros(B, dtype=torch.long)  # any labels — answer is symmetric

    loss = edl_loss(alpha, labels, num_classes=K)
    expected = (K - 1) * (K + 2) / (K * (K + 1))

    assert math.isclose(loss.item(), expected, abs_tol=1e-6), (
        f"K={K}: expected {expected}, got {loss.item()}"
    )


# -----------------------------------------------------------
# Test 3 — KL is exactly zero for the vacuous case
# -----------------------------------------------------------


@pytest.mark.parametrize("K", [2, 3, 5])
def test_03_kl_zero_for_vacuous(K: int) -> None:
    """alpha = 1 -> adjusted α̃ = y + (1-y)*1 = 1 -> KL = 0."""
    B = 6
    alpha = torch.ones(B, K)
    labels = torch.randint(0, K, (B,))

    loss = kl_to_uniform(alpha, labels, num_classes=K)
    assert loss.abs().item() < 1e-6, f"KL should be exactly 0, got {loss.item()}"


# -----------------------------------------------------------
# Test 4 — KL is positive and monotonic in incorrect-class evidence
# -----------------------------------------------------------


def test_04_kl_monotonic_in_incorrect_evidence() -> None:
    """Pile evidence onto an incorrect class — KL must increase monotonically
    and be strictly positive."""
    K = 3
    labels = torch.zeros(1, dtype=torch.long)  # correct class is 0
    losses = []
    for incorrect_evidence in [0.5, 1.0, 2.0, 5.0, 10.0, 50.0]:
        alpha = torch.tensor([[1.0, 1.0 + incorrect_evidence, 1.0]])
        loss = kl_to_uniform(alpha, labels, num_classes=K)
        losses.append(loss.item())

    assert all(l > 0 for l in losses), f"All KL values should be positive, got {losses}"
    for prev, curr in zip(losses[:-1], losses[1:]):
        assert curr > prev, f"KL should be strictly increasing: {losses}"


# -----------------------------------------------------------
# Test 5 — ConfTr returns a differentiable scalar
# -----------------------------------------------------------


def test_05_conftr_differentiable_scalar() -> None:
    """ConfTr returns a scalar that propagates gradients to the scores."""
    _seed(0)
    B, K = 16, 4
    scores = torch.rand(B, K, requires_grad=True)
    labels = torch.randint(0, K, (B,))

    loss = conftr_set_size_penalty(
        scores, labels, alpha_target=0.1, temperature=1.0
    )

    assert loss.dim() == 0, f"loss should be scalar, got shape {tuple(loss.shape)}"
    assert loss.requires_grad, "loss should require gradients"

    loss.backward()
    assert scores.grad is not None
    assert torch.any(scores.grad != 0), "gradient should be non-zero on at least some scores"


# -----------------------------------------------------------
# Test 6 — ConfTr collapses to empirical set size with hard sigmoid
# -----------------------------------------------------------


def test_06_conftr_hard_sigmoid_equals_set_size() -> None:
    """Replace the soft sigmoid with a hard step. The result must equal the
    empirical mean prediction-set size at threshold q̂."""
    _seed(0)
    B, K = 12, 3
    scores = torch.rand(B, K)
    labels = torch.randint(0, K, (B,))
    alpha_target = 0.2

    # Reproduce the internal split & quantile exactly:
    half = B // 2
    scores_cal = scores[:half]
    labels_cal = labels[:half]
    scores_pred = scores[half:]
    cal_true_scores = scores_cal.gather(1, labels_cal.long().unsqueeze(-1)).squeeze(-1)
    q = torch.quantile(cal_true_scores, q=1.0 - alpha_target)

    # Hard step: include class iff score ≤ q.
    hard_step = lambda m: (m >= 0).float()
    hard_sizes = _set_size_at_threshold(scores_pred, q, hard_step)  # (B/2,)
    expected = hard_sizes.mean()

    # Direct empirical mean set size:
    empirical = (scores_pred <= q).float().sum(dim=-1).mean()

    assert torch.allclose(expected, empirical), (
        f"hard-step set size {expected.item()} should equal empirical "
        f"{empirical.item()}"
    )


# -----------------------------------------------------------
# Test 7 — Reconstruction loss is zero for perfect reconstruction
# -----------------------------------------------------------


def test_07_reconstruction_zero_for_perfect() -> None:
    """If the reconstruction head is the identity and the bottleneck
    equals the modality embedding, the loss is zero."""
    B, M, d = 4, 3, 8
    embedding = torch.randn(B, d)
    # All modalities are the same as the bottleneck.
    per_modality_embeddings = embedding.unsqueeze(1).expand(B, M, d).contiguous()
    presence_mask = torch.ones(B, M, dtype=torch.bool)

    # Identity reconstruction heads (no bias):
    heads = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(M)])
    for h in heads:
        with torch.no_grad():
            h.weight.copy_(torch.eye(d))

    loss = aux_reconstruction_loss(embedding, per_modality_embeddings, presence_mask, heads)
    assert loss.abs().item() < 1e-6, f"perfect reconstruction should yield 0, got {loss.item()}"


# -----------------------------------------------------------
# Test 8 — Reconstruction loss excludes absent modalities
# -----------------------------------------------------------


def test_08_reconstruction_excludes_absent() -> None:
    """Perturbing absent-modality embeddings must not change the loss."""
    _seed(0)
    B, M, d = 6, 4, 12
    bottleneck = torch.randn(B, d)
    embeddings = torch.randn(B, M, d)
    # Mark modalities 2 and 3 absent for sample 0; nothing absent elsewhere.
    presence_mask = torch.ones(B, M, dtype=torch.bool)
    presence_mask[0, 2] = False
    presence_mask[0, 3] = False
    presence_mask[3, 1] = False

    heads = nn.ModuleList([nn.Linear(d, d) for _ in range(M)])

    loss_before = aux_reconstruction_loss(bottleneck, embeddings, presence_mask, heads)

    # Perturb only the absent-modality embeddings.
    perturbed = embeddings.clone()
    perturbed[0, 2] += torch.randn(d) * 100.0
    perturbed[0, 3] += torch.randn(d) * 100.0
    perturbed[3, 1] += torch.randn(d) * 100.0

    loss_after = aux_reconstruction_loss(bottleneck, perturbed, presence_mask, heads)

    assert torch.allclose(loss_before, loss_after, atol=1e-6), (
        f"absent-modality perturbation should not change loss: "
        f"{loss_before.item()} vs {loss_after.item()}"
    )


# -----------------------------------------------------------
# Test 9 — TotalLoss KL annealing schedule
# -----------------------------------------------------------


def test_09_total_loss_annealing_schedule() -> None:
    """Annealing length 10: at epoch 0 → 0, 5 → 0.5·λ_max, 10 → λ_max, 20 → λ_max."""
    total = TotalLoss(lambda_kl_max=1.0, annealing_length=10)
    assert total.kl_schedule(0) == pytest.approx(0.0)
    assert total.kl_schedule(5) == pytest.approx(0.5)
    assert total.kl_schedule(10) == pytest.approx(1.0)
    assert total.kl_schedule(20) == pytest.approx(1.0)

    # With non-unity λ_max:
    total2 = TotalLoss(lambda_kl_max=2.5, annealing_length=10)
    assert total2.kl_schedule(0) == pytest.approx(0.0)
    assert total2.kl_schedule(5) == pytest.approx(1.25)
    assert total2.kl_schedule(10) == pytest.approx(2.5)
    assert total2.kl_schedule(100) == pytest.approx(2.5)


# -----------------------------------------------------------
# Test 10 — TotalLoss with use_conftr=False has zero set component
# -----------------------------------------------------------


def test_10_total_loss_use_conftr_false_zero_set() -> None:
    """With use_conftr=False the set component is exactly zero regardless of input scores."""
    _seed(0)
    B, K, M, d = 8, 3, 4, 16
    total = TotalLoss(
        lambda_kl_max=1.0, lambda_set=0.01, lambda_div=0.1,
        annealing_length=10, alpha_target=0.1, temperature=1.0,
        use_conftr=False,
    )
    alpha = torch.rand(B, K) * 5.0 + 1.0
    inputs = {
        "combined_alpha": alpha,
        "per_modality_alpha": torch.rand(B, M, K) * 5.0 + 1.0,
        "scores": torch.randn(B, K),  # arbitrary — must be ignored
        "labels": torch.randint(0, K, (B,)),
        "bottleneck_repr": torch.randn(B, d),
        "per_modality_embeddings": torch.randn(B, M, d),
        "presence_mask": torch.ones(B, M, dtype=torch.bool),
        "reconstruction_heads": nn.ModuleList([nn.Linear(d, d) for _ in range(M)]),
        "epoch": 5,
    }
    out = total(inputs)
    assert out["set"].abs().item() == 0.0, f"set component must be zero, got {out['set'].item()}"

    # Sanity: it should also not require 'scores' at all.
    inputs_no_scores = {k: v for k, v in inputs.items() if k != "scores"}
    out2 = total(inputs_no_scores)
    assert out2["set"].abs().item() == 0.0


# ===========================================================================
# Additional sanity checks
# ===========================================================================


# -----------------------------------------------------------
# Sanity 1 — TotalLoss forward returns the expected keys
# -----------------------------------------------------------


def test_sanity_total_loss_output_keys() -> None:
    _seed(0)
    B, K, M, d = 8, 3, 2, 16
    total = TotalLoss(use_conftr=True, annealing_length=5)
    inputs = {
        "combined_alpha": torch.rand(B, K) * 5.0 + 1.0,
        "per_modality_alpha": torch.rand(B, M, K) * 5.0 + 1.0,
        "scores": torch.rand(B, K),
        "labels": torch.randint(0, K, (B,)),
        "bottleneck_repr": torch.randn(B, d),
        "per_modality_embeddings": torch.randn(B, M, d),
        "presence_mask": torch.ones(B, M, dtype=torch.bool),
        "reconstruction_heads": nn.ModuleList([nn.Linear(d, d) for _ in range(M)]),
        "epoch": 3,
    }
    out = total(inputs)
    assert set(out.keys()) == {"total", "edl", "kl", "set", "div", "lambda_kl"}
    for k in ["total", "edl", "kl", "set", "div", "lambda_kl"]:
        assert out[k].dim() == 0, f"{k} should be scalar, got {out[k].shape}"
    # The annealed weight at epoch 3, annealing_length 5 = 3/5 = 0.6.
    assert out["lambda_kl"].item() == pytest.approx(0.6)


# -----------------------------------------------------------
# Sanity 2 — TotalLoss total backward propagates gradients
# -----------------------------------------------------------


def test_sanity_total_loss_backward_propagates() -> None:
    _seed(0)
    B, K, M, d = 8, 3, 2, 16
    total = TotalLoss(use_conftr=True, annealing_length=10)

    alpha = torch.rand(B, K).clamp_min(1e-3) * 5.0 + 1.0
    alpha = alpha.detach().requires_grad_(True)
    scores = torch.rand(B, K).requires_grad_(True)
    bottleneck = torch.randn(B, d, requires_grad=True)
    embeds = torch.randn(B, M, d, requires_grad=True)

    inputs = {
        "combined_alpha": alpha,
        "per_modality_alpha": torch.rand(B, M, K) * 5.0 + 1.0,
        "scores": scores,
        "labels": torch.randint(0, K, (B,)),
        "bottleneck_repr": bottleneck,
        "per_modality_embeddings": embeds,
        "presence_mask": torch.ones(B, M, dtype=torch.bool),
        "reconstruction_heads": nn.ModuleList([nn.Linear(d, d) for _ in range(M)]),
        "epoch": 5,
    }
    out = total(inputs)
    out["total"].backward()
    assert alpha.grad is not None and torch.any(alpha.grad != 0)
    assert scores.grad is not None and torch.any(scores.grad != 0)
    assert bottleneck.grad is not None and torch.any(bottleneck.grad != 0)
    assert embeds.grad is not None and torch.any(embeds.grad != 0)


# -----------------------------------------------------------
# Sanity 3 — Input validation
# -----------------------------------------------------------


def test_sanity_edl_shape_validation() -> None:
    with pytest.raises(ValueError):
        edl_loss(torch.ones(3, 4), torch.zeros(3, dtype=torch.long), num_classes=5)
    with pytest.raises(ValueError):
        edl_loss(torch.ones(3, 4), torch.zeros(2, dtype=torch.long), num_classes=4)


def test_sanity_conftr_argument_validation() -> None:
    scores = torch.rand(4, 3)
    labels = torch.zeros(4, dtype=torch.long)
    with pytest.raises(ValueError):
        conftr_set_size_penalty(scores, labels, alpha_target=1.5, temperature=1.0)
    with pytest.raises(ValueError):
        conftr_set_size_penalty(scores, labels, alpha_target=0.1, temperature=-1.0)


# -----------------------------------------------------------
# Sanity 4 — kl_to_uniform produces finite, non-NaN values for typical inputs
# -----------------------------------------------------------


def test_sanity_kl_finite_for_typical_inputs() -> None:
    _seed(0)
    B, K = 32, 5
    alpha = torch.rand(B, K) * 20.0 + 1.0  # in [1, 21]
    labels = torch.randint(0, K, (B,))
    loss = kl_to_uniform(alpha, labels, num_classes=K)
    assert torch.isfinite(loss).item()
    assert loss.item() >= 0  # KL is non-negative


# -----------------------------------------------------------
# Sanity 5 — All-absent batch: reconstruction loss is 0 (and graph-safe)
# -----------------------------------------------------------


def test_sanity_reconstruction_all_absent() -> None:
    B, M, d = 4, 3, 8
    bottleneck = torch.randn(B, d, requires_grad=True)
    embeds = torch.randn(B, M, d)
    mask = torch.zeros(B, M, dtype=torch.bool)
    heads = nn.ModuleList([nn.Linear(d, d) for _ in range(M)])

    loss = aux_reconstruction_loss(bottleneck, embeds, mask, heads)
    assert loss.item() == 0.0
    # Should still be a leaf-attached scalar that supports backward without error.
    loss.backward()
