"""Tests for MCCF Module 7 — Mondrian Conformal Calibrator.

Implements all 10 validation tests from §7.6 of the specification,
plus a small set of additional sanity checks.

Run with::

    PYTHONPATH=. python -m pytest tests/test_module7.py -v
"""

from __future__ import annotations

import math
import os
import warnings

import pytest
import torch

from mccf.conformal import MondrianCalibrator, compute_score


def _seed(seed: int = 0) -> None:
    torch.manual_seed(seed)


# ===========================================================================
# §7.6 Tests
# ===========================================================================


# -----------------------------------------------------------
# Test 1 — compute_score shapes (both modes)
# -----------------------------------------------------------


def test_01_score_function_shape() -> None:
    """Per-label mode returns (B,); 'all' mode returns (B, K)."""
    B, K = 8, 3
    alpha = torch.rand(B, K) * 5.0 + 1.0
    labels = torch.randint(0, K, (B,))

    scores_per_label = compute_score(
        alpha, labels, lambda_u=0.5, num_classes=K
    )
    assert scores_per_label.shape == (B,)

    scores_all = compute_score(
        alpha, "all", lambda_u=0.5, num_classes=K
    )
    assert scores_all.shape == (B, K)


# -----------------------------------------------------------
# Test 2 — Score increases with vacuity (with the gap proportional to λ_u)
# -----------------------------------------------------------


def test_02_score_increases_with_vacuity() -> None:
    """Two batches with identical π but different S → different vacuities.
    The higher-vacuity batch has higher scores by Δ ≈ λ_u (u_high - u_low)."""
    B, K = 16, 3
    # Same π (uniform), different S.
    alpha_low = 100.0 * torch.ones(B, K)   # S = 300, u = K/S = 0.01
    alpha_high = 1.0 * torch.ones(B, K)    # S = 3,   u = K/S = 1.0
    labels = torch.randint(0, K, (B,))
    lambda_u = 0.5

    s_low = compute_score(alpha_low, labels, lambda_u=lambda_u, num_classes=K)
    s_high = compute_score(alpha_high, labels, lambda_u=lambda_u, num_classes=K)

    assert (s_high > s_low).all()
    # Difference must equal λ_u * (u_high - u_low) since π is identical.
    expected_gap = lambda_u * (K / 3.0 - K / 300.0)
    actual_gap = (s_high - s_low).mean().item()
    assert math.isclose(actual_gap, expected_gap, abs_tol=1e-5), (
        f"expected gap {expected_gap}, got {actual_gap}"
    )


# -----------------------------------------------------------
# Test 3 — Score decomposability for the vacuous Dirichlet
# -----------------------------------------------------------


@pytest.mark.parametrize("K", [2, 3, 5])
@pytest.mark.parametrize("lambda_u", [0.0, 0.5, 1.0])
def test_03_vacuous_score_closed_form(K: int, lambda_u: float) -> None:
    """For α = 1, the true-label score equals (K-1)/K + λ_u·1."""
    B = 4
    alpha = torch.ones(B, K)
    labels = torch.randint(0, K, (B,))

    s = compute_score(alpha, labels, lambda_u=lambda_u, num_classes=K)
    expected = (K - 1) / K + lambda_u * 1.0  # vacuity u = K/S = K/K = 1
    assert torch.allclose(
        s, torch.full((B,), expected), atol=1e-6
    ), f"expected {expected}, got {s.tolist()}"


# -----------------------------------------------------------
# Test 4 — Partitioning: 15 subsets, ≈ 100 points each
# -----------------------------------------------------------


def test_04_calibrator_partitioning() -> None:
    """1500 calibration points evenly distributed across 15 non-empty
    subsets of M=4 modalities. After fit, the counts dictionary has
    exactly 15 keys with ~100 points each."""
    _seed(0)
    M, K = 4, 3
    n_per_subset = 100
    # Build the 15 non-empty masks deterministically.
    masks_per_subset = []
    for code in range(1, 2 ** M):  # 1..15
        bits = [(code >> j) & 1 == 1 for j in range(M)]
        masks_per_subset.append(bits)
    all_masks = []
    for bits in masks_per_subset:
        all_masks.extend([bits] * n_per_subset)
    masks = torch.tensor(all_masks, dtype=torch.bool)
    scores = torch.rand(masks.shape[0])

    calib = MondrianCalibrator(
        num_modalities=M, num_classes=K, lambda_u=0.5, alpha_target=0.1,
    )
    info = calib.fit(scores, masks)

    assert len(info["counts"]) == 15
    for key, count in info["counts"].items():
        assert count == n_per_subset, f"{key}: expected {n_per_subset}, got {count}"


# -----------------------------------------------------------
# Test 5 — Quantile correctness on Uniform[0,1] scores
# -----------------------------------------------------------


def test_05_quantile_correctness_uniform_scores() -> None:
    """For Uniform[0,1] scores with n_s=100, α=0.1, the conformal quantile
    is the 91st-smallest order statistic ≈ 0.91 (within sampling noise)."""
    _seed(0)
    M, K = 4, 3
    n_per_subset = 100
    masks_per_subset = []
    for code in range(1, 2 ** M):
        bits = [(code >> j) & 1 == 1 for j in range(M)]
        masks_per_subset.append(bits)
    all_masks = []
    for bits in masks_per_subset:
        all_masks.extend([bits] * n_per_subset)
    masks = torch.tensor(all_masks, dtype=torch.bool)
    scores = torch.rand(masks.shape[0])  # ~ U[0, 1]

    calib = MondrianCalibrator(
        num_modalities=M, num_classes=K, lambda_u=0.5, alpha_target=0.1,
    )
    info = calib.fit(scores, masks)

    expected_level = math.ceil((n_per_subset + 1) * 0.9) / n_per_subset  # 91/100 = 0.91
    # Per-subset SD of the 91st-smallest U[0,1] order statistic with n=100 is
    # ≈ 0.030. ±0.07 ≈ 2.3 SD per subset, which gives >99% probability that
    # all 15 subsets pass simultaneously — the spec's "to within sampling
    # noise" formalised against the multiple-comparison effect across 15 keys.
    for key, q in info["quantiles"].items():
        assert math.isfinite(q), f"{key}: expected finite quantile, got {q}"
        assert abs(q - expected_level) < 0.07, (
            f"{key}: expected ≈ {expected_level}, got {q} (tolerance ±0.07)"
        )


# -----------------------------------------------------------
# Test 6 — Empirical coverage on a calibrated synthetic problem
# -----------------------------------------------------------


def test_06_empirical_coverage_on_calibrated_problem() -> None:
    """Construct a synthetic problem where scores are calibrated: the
    true-label score is Uniform[0, 1] conditional on the mask. Split into
    calibration and test halves; coverage on the test half should be
    within ±3% of (1 - α) = 0.9 for n_test = 200 per subset."""
    _seed(0)
    M, K = 3, 4    # 2^3 - 1 = 7 subsets to keep the test fast
    alpha_target = 0.1

    n_cal_per_subset = 1000
    # The spec quotes ±3% with n=200 per subset; that's tight because the
    # *quantile-estimation* variance from finite n_cal dominates (SD ≈ 0.021
    # at n_cal=200), and combined with 7 subsets the union-bound failure rate
    # is ~70%. We bump both calibration and test sizes to 1000: per-subset
    # SD shrinks to ~0.012, and 3% becomes ~2.5 SD per subset — reliable
    # across all 7 keys. The implementation behaviour being tested
    # (per-subset coverage near 1-α) is unchanged.
    n_test_per_subset = 1000

    # Build per-subset masks and synthetic data.
    subset_masks = []
    for code in range(1, 2 ** M):
        bits = [(code >> j) & 1 == 1 for j in range(M)]
        subset_masks.append(bits)

    cal_masks_list = []
    cal_scores_list = []
    test_masks_list = []
    test_per_class_scores = []
    test_labels = []

    for bits in subset_masks:
        # Cal: true-label score ~ U[0, 1].
        cal_masks_list.extend([bits] * n_cal_per_subset)
        cal_scores_list.append(torch.rand(n_cal_per_subset))
        # Test: same distribution. Use per-class score matrix where
        # the true-label column is U[0, 1] and other columns are larger
        # so they sit above the quantile (won't be in the set).
        test_masks_list.extend([bits] * n_test_per_subset)
        scores_block = torch.full(
            (n_test_per_subset, K), 5.0   # very high → never in set
        )
        labels_block = torch.randint(0, K, (n_test_per_subset,))
        true_scores = torch.rand(n_test_per_subset)
        scores_block.scatter_(1, labels_block.unsqueeze(-1), true_scores.unsqueeze(-1))
        test_per_class_scores.append(scores_block)
        test_labels.append(labels_block)

    cal_scores = torch.cat(cal_scores_list)
    cal_masks = torch.tensor(cal_masks_list, dtype=torch.bool)
    test_per_class_scores_t = torch.cat(test_per_class_scores, dim=0)
    test_masks = torch.tensor(test_masks_list, dtype=torch.bool)
    test_labels_t = torch.cat(test_labels, dim=0)

    calib = MondrianCalibrator(
        num_modalities=M, num_classes=K,
        lambda_u=0.0, alpha_target=alpha_target,
    )
    calib.fit(cal_scores, cal_masks)
    report = calib.coverage_report(
        test_per_class_scores_t, test_masks, test_labels_t,
    )

    target = 1.0 - alpha_target
    for key, cov in report["per_subset_coverage"].items():
        # Conformal target is 1 - alpha. With finite samples, expect
        # cov to be ≥ 1 - alpha on average; we allow ±3% slack per spec.
        assert abs(cov - target) < 0.03, (
            f"{key}: coverage {cov} not within 3% of {target}"
        )


# -----------------------------------------------------------
# Test 7 — Manual set membership
# -----------------------------------------------------------


def test_07_prediction_set_membership() -> None:
    """With manually constructed per-class scores so that two classes are
    below the quantile and one is above, the prediction set contains
    exactly those two."""
    _seed(0)
    M, K = 2, 3
    alpha_target = 0.1

    # Build a calibration set with one subset of 200 points, scores = 0.0.
    # Then the conformal quantile is 0.0; the kth smallest of 200 zeros is 0.
    masks = torch.ones(200, M, dtype=torch.bool)  # subset (True, True)
    scores = torch.zeros(200)
    calib = MondrianCalibrator(
        num_modalities=M, num_classes=K, lambda_u=0.0, alpha_target=alpha_target,
    )
    info = calib.fit(scores, masks)
    # Sanity: the quantile is 0.0.
    key = tuple([True] * M)
    assert math.isfinite(info["quantiles"][key])
    q = info["quantiles"][key]
    assert q == pytest.approx(0.0, abs=1e-6)

    # Manually constructed per-class scores:
    # row 0: [0.0, -0.1, 0.5]  → classes 0 and 1 in set (≤ 0), class 2 out
    per_class = torch.tensor([[0.0, -0.1, 0.5]])
    mask = torch.tensor([[True, True]])
    sets = calib.predict_set(per_class, mask)
    assert sets.shape == (1, K)
    assert sets[0, 0].item() is True or sets[0, 0].item() == True
    assert sets[0, 1].item() is True or sets[0, 1].item() == True
    assert sets[0, 2].item() is False or sets[0, 2].item() == False


# -----------------------------------------------------------
# Test 8 — Underpopulated subset warning / clustering
# -----------------------------------------------------------


def test_08_underpopulated_subset_warning() -> None:
    """With one subset having only 5 calibration points (and α=0.1,
    so the floor is 10), a warning is issued and the quantile is +inf."""
    _seed(0)
    M, K = 3, 3
    alpha_target = 0.1

    # Subset (True, True, True) gets only 5 points.
    sparse_mask = torch.tensor([[True, True, True]] * 5, dtype=torch.bool)
    sparse_scores = torch.rand(5)
    # Subset (True, False, False) gets 200 points.
    dense_mask = torch.tensor([[True, False, False]] * 200, dtype=torch.bool)
    dense_scores = torch.rand(200)

    masks = torch.cat([sparse_mask, dense_mask], dim=0)
    scores = torch.cat([sparse_scores, dense_scores], dim=0)

    calib = MondrianCalibrator(
        num_modalities=M, num_classes=K, lambda_u=0.5, alpha_target=alpha_target,
        cluster_underpopulated_subsets=False,
    )
    with pytest.warns(UserWarning):
        info = calib.fit(scores, masks)
    sparse_key = (True, True, True)
    assert sparse_key in info["insufficient_for_guarantee"]
    assert math.isinf(info["quantiles"][sparse_key])

    # With clustering enabled, the sparse subset is merged.
    sparse_key = (True, True, True)
    # Provide a Hamming-distance-1 neighbour with enough points.
    neighbour_mask = torch.tensor([[True, True, False]] * 100, dtype=torch.bool)
    neighbour_scores = torch.rand(100)
    masks_with_neighbour = torch.cat([sparse_mask, neighbour_mask, dense_mask], dim=0)
    scores_with_neighbour = torch.cat([sparse_scores, neighbour_scores, dense_scores], dim=0)
    calib_cluster = MondrianCalibrator(
        num_modalities=M, num_classes=K, lambda_u=0.5, alpha_target=alpha_target,
        cluster_underpopulated_subsets=True,
    )
    with pytest.warns(UserWarning):
        info2 = calib_cluster.fit(scores_with_neighbour, masks_with_neighbour)
    # The sparse subset must appear in the merge log under some anchor.
    merged_subsets = [s for members in info2["merged_into"].values() for s in members]
    assert sparse_key in merged_subsets
    # And its quantile is now finite.
    assert math.isfinite(info2["quantiles"][sparse_key])


# -----------------------------------------------------------
# Test 9 — save/load round-trip preserves predict_set output
# -----------------------------------------------------------


def test_09_save_load_round_trip(tmp_path) -> None:
    """Fit, save, instantiate a fresh calibrator, load, and verify that
    predict_set produces identical output on the same input."""
    _seed(0)
    M, K = 3, 4
    n = 300
    masks = torch.randint(0, 2, (n, M), dtype=torch.bool)
    # Make sure no all-zero mask sneaks in.
    rows_all_zero = ~masks.any(dim=-1)
    if rows_all_zero.any():
        masks[rows_all_zero, 0] = True
    scores = torch.rand(n)
    calib = MondrianCalibrator(
        num_modalities=M, num_classes=K, lambda_u=0.5, alpha_target=0.2,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calib.fit(scores, masks)

    # Reference prediction sets.
    test_scores = torch.rand(50, K)
    test_masks = masks[:50]
    ref_sets = calib.predict_set(test_scores, test_masks)

    path = tmp_path / "calib.pt"
    calib.save(path)

    fresh = MondrianCalibrator(
        num_modalities=M, num_classes=K, lambda_u=0.0, alpha_target=0.2,
    )
    fresh.load(path)
    new_sets = fresh.predict_set(test_scores, test_masks)

    assert torch.equal(ref_sets, new_sets)
    # And quantile tables match exactly.
    assert fresh.quantiles == calib.quantiles


# -----------------------------------------------------------
# Test 10 — coverage_report returns the right structure
# -----------------------------------------------------------


def test_10_coverage_report_structure() -> None:
    """coverage_report returns the keys: per-subset coverage, per-subset
    average set size, marginal coverage, marginal average set size."""
    _seed(0)
    M, K = 2, 3
    masks = torch.randint(0, 2, (400, M), dtype=torch.bool)
    masks[~masks.any(dim=-1), 0] = True
    scores = torch.rand(400)
    calib = MondrianCalibrator(
        num_modalities=M, num_classes=K, lambda_u=0.5, alpha_target=0.1,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calib.fit(scores, masks)

    test_scores = torch.rand(200, K)
    test_masks = torch.randint(0, 2, (200, M), dtype=torch.bool)
    test_masks[~test_masks.any(dim=-1), 0] = True
    test_labels = torch.randint(0, K, (200,))

    report = calib.coverage_report(test_scores, test_masks, test_labels)

    expected_keys = {
        "per_subset_coverage", "per_subset_avg_set_size", "per_subset_count",
        "marginal_coverage", "marginal_avg_set_size", "alpha_target",
    }
    assert set(report.keys()) == expected_keys
    assert isinstance(report["per_subset_coverage"], dict)
    assert isinstance(report["per_subset_avg_set_size"], dict)
    assert isinstance(report["per_subset_count"], dict)
    assert isinstance(report["marginal_coverage"], float)
    assert isinstance(report["marginal_avg_set_size"], float)
    assert 0.0 <= report["marginal_coverage"] <= 1.0
    assert 0.0 <= report["marginal_avg_set_size"] <= K


# ===========================================================================
# Sanity checks
# ===========================================================================


def test_sanity_compute_score_argument_validation() -> None:
    alpha = torch.rand(4, 3) + 1.0
    with pytest.raises(ValueError):
        compute_score(alpha, "not_all", lambda_u=0.5, num_classes=3)
    with pytest.raises(ValueError):
        compute_score(alpha, torch.zeros(5, dtype=torch.long), lambda_u=0.5, num_classes=3)
    with pytest.raises(ValueError):
        compute_score(torch.rand(4, 4), torch.zeros(4, dtype=torch.long), lambda_u=0.5, num_classes=3)


def test_sanity_predict_set_before_fit_raises() -> None:
    calib = MondrianCalibrator(num_modalities=2, num_classes=3, lambda_u=0.5, alpha_target=0.1)
    with pytest.raises(RuntimeError):
        calib.predict_set(torch.rand(4, 3), torch.ones(4, 2, dtype=torch.bool))


def test_sanity_load_mismatched_constructor_raises(tmp_path) -> None:
    M, K = 3, 4
    masks = torch.ones(100, M, dtype=torch.bool)
    scores = torch.rand(100)
    calib = MondrianCalibrator(num_modalities=M, num_classes=K, lambda_u=0.5, alpha_target=0.1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calib.fit(scores, masks)
    path = tmp_path / "calib.pt"
    calib.save(path)
    # Mismatched K must raise.
    wrong = MondrianCalibrator(num_modalities=M, num_classes=K + 1, lambda_u=0.5, alpha_target=0.1)
    with pytest.raises(ValueError):
        wrong.load(path)


def test_sanity_unseen_mask_at_predict_warns_and_returns_full_set() -> None:
    M, K = 2, 3
    # Fit on subset (T, T) only.
    masks = torch.ones(200, M, dtype=torch.bool)
    scores = torch.rand(200)
    calib = MondrianCalibrator(num_modalities=M, num_classes=K, lambda_u=0.5, alpha_target=0.1)
    calib.fit(scores, masks)
    # Test with unseen mask (T, F).
    test_scores = torch.rand(3, K)
    test_mask = torch.tensor([[True, False]] * 3, dtype=torch.bool)
    with pytest.warns(UserWarning):
        sets = calib.predict_set(test_scores, test_mask)
    # Conservative: every class in set.
    assert sets.all().item()


def test_sanity_marginal_coverage_close_to_target_marginal_case() -> None:
    """Marginal coverage (no Mondrian split: all rows same mask) is close to 1 - α."""
    _seed(0)
    M, K = 2, 3
    alpha_target = 0.1
    n_cal = 500
    masks_cal = torch.ones(n_cal, M, dtype=torch.bool)
    scores_cal = torch.rand(n_cal)

    calib = MondrianCalibrator(
        num_modalities=M, num_classes=K, lambda_u=0.0, alpha_target=alpha_target,
    )
    calib.fit(scores_cal, masks_cal)

    n_test = 1000
    test_masks = torch.ones(n_test, M, dtype=torch.bool)
    test_labels = torch.randint(0, K, (n_test,))
    # Calibrated test: true-label score ~ U[0,1]; other classes far above.
    test_scores = torch.full((n_test, K), 5.0)
    true_scores = torch.rand(n_test)
    test_scores.scatter_(1, test_labels.unsqueeze(-1), true_scores.unsqueeze(-1))

    report = calib.coverage_report(test_scores, test_masks, test_labels)
    assert abs(report["marginal_coverage"] - (1.0 - alpha_target)) < 0.03


def test_sanity_compute_score_consumed_by_calibrator_end_to_end() -> None:
    """compute_score → calibrator.fit → predict_set wires up cleanly with no
    shape surprises."""
    _seed(0)
    B, M, K = 200, 3, 4
    alpha = torch.rand(B, K) * 5.0 + 1.0
    masks = torch.randint(0, 2, (B, M), dtype=torch.bool)
    masks[~masks.any(dim=-1), 0] = True
    labels = torch.randint(0, K, (B,))

    calib_scores = compute_score(alpha, labels, lambda_u=0.5, num_classes=K)
    assert calib_scores.shape == (B,)

    calib = MondrianCalibrator(
        num_modalities=M, num_classes=K, lambda_u=0.5, alpha_target=0.2,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calib.fit(calib_scores, masks)

    per_class_scores = compute_score(alpha, "all", lambda_u=0.5, num_classes=K)
    sets = calib.predict_set(per_class_scores, masks)
    assert sets.shape == (B, K)
    assert sets.dtype == torch.bool
