"""Mondrian Conformal Calibrator — Module 7 of MCCF.

Implements the post-training calibration step that converts the trained
MCCF model's evidential outputs into prediction sets with formal
group-conditional coverage guarantees.

Two public surfaces are exposed:

``compute_score`` (pure function)
    The hybrid evidential-conformal non-conformity score

    .. math::
        r(\\mathbf{x}, y, \\mathbf{s}) = 1 - \\pi_y + \\lambda_u \\cdot u

    where :math:`\\pi_y = \\alpha_y / S` is the Dirichlet-mean probability for
    class :math:`y` and :math:`u = K / S` is the combined vacuity
    (:math:`S = \\sum_k \\alpha_k`). It is callable with either specific
    integer labels (returns per-sample scores ``(B,)``) or
    ``labels_or_all_classes="all"`` (returns per-class scores ``(B, K)``).
    The latter mode is consumed by ``predict_set`` and by the ConfTr
    penalty in Module 6.

``MondrianCalibrator`` (class)
    Partitions a held-out calibration set by modality-presence mask,
    computes a per-subset finite-sample-corrected quantile of the true-
    label scores, and at inference time returns the set of classes whose
    score is below the relevant per-subset quantile.

Finite-sample correction
------------------------
The empirical quantile uses the standard conformal correction

    k = ceil((n_s + 1) * (1 - alpha))

i.e. the k-th smallest order statistic on the per-subset score set,
falling back to ``+inf`` (set = full label space) when ``k > n_s``. This
is what makes the split-conformal coverage guarantee finite-sample
valid; using the asymptotic ``(1 - alpha)``-quantile would produce
empirically-too-low coverage on small per-subset calibration sets
(spec §7.4).

Mask hashing
------------
Subsets are keyed by Python tuples of booleans (one bool per modality).
This is a stable, hashable representation that round-trips cleanly
through ``torch.save`` / ``torch.load`` and is friendly to inspection
and JSON dumping if needed.
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch


# ============================================================================
# Pure function: compute_score
# ============================================================================


def compute_score(
    combined_alpha: torch.Tensor,
    labels_or_all_classes: Union[torch.Tensor, str],
    lambda_u: float,
    num_classes: int,
) -> torch.Tensor:
    """Hybrid evidential-conformal non-conformity score.

    .. math::
        r(\\mathbf{x}, y, \\mathbf{s}) = 1 - \\pi_y + \\lambda_u \\cdot u

    Parameters
    ----------
    combined_alpha : Tensor of shape ``(B, K)``
        Strictly positive Dirichlet parameter, typically produced by
        Module 5 (Dempster-Shafer fusion of per-modality and global
        evidence).
    labels_or_all_classes : LongTensor of shape ``(B,)`` *or* ``"all"``
        - If a tensor: per-sample true labels. Returns scores for the
          true label only (shape ``(B,)``), used during calibration.
        - If the string ``"all"``: returns the per-class score matrix
          (shape ``(B, K)``), used at inference for set membership and
          by the ConfTr penalty in Module 6.
    lambda_u : float
        Weight on the vacuity term. ``lambda_u = 0`` recovers the pure
        ``1 - π_y`` score (the APS-like score of Romano et al., 2020,
        evaluated at the Dirichlet mean); ``lambda_u > 0`` adds an
        evidential penalty proportional to the combined vacuity, which
        increases scores in high-uncertainty regions.
    num_classes : int
        ``K``. Used for shape checks and for computing vacuity.

    Returns
    -------
    Tensor
        Shape ``(B,)`` if ``labels_or_all_classes`` is a tensor,
        ``(B, K)`` if it is ``"all"``.
    """
    if combined_alpha.dim() != 2 or combined_alpha.shape[-1] != num_classes:
        raise ValueError(
            f"compute_score: combined_alpha must have shape (B, {num_classes}), "
            f"got {tuple(combined_alpha.shape)}"
        )

    S = combined_alpha.sum(dim=-1, keepdim=True)            # (B, 1)
    pi = combined_alpha / S                                  # (B, K)
    u = float(num_classes) / S                               # (B, 1) — broadcast scalar

    if isinstance(labels_or_all_classes, str):
        if labels_or_all_classes != "all":
            raise ValueError(
                f"compute_score: when labels_or_all_classes is a string, it "
                f"must equal 'all', got {labels_or_all_classes!r}"
            )
        return (1.0 - pi) + lambda_u * u                     # (B, K)

    labels = labels_or_all_classes
    if labels.dim() != 1 or labels.shape[0] != combined_alpha.shape[0]:
        raise ValueError(
            f"compute_score: labels must have shape ({combined_alpha.shape[0]},), "
            f"got {tuple(labels.shape)}"
        )
    pi_y = pi.gather(1, labels.long().unsqueeze(-1)).squeeze(-1)  # (B,)
    return (1.0 - pi_y) + lambda_u * u.squeeze(-1)                # (B,)


# ============================================================================
# Helpers (mask hashing and per-subset quantile)
# ============================================================================


def _mask_to_key(mask: torch.Tensor) -> Tuple[bool, ...]:
    """Hashable tuple-of-bools representation of a 1-D mask of shape (M,)."""
    return tuple(bool(x.item()) for x in mask)


def _conformal_quantile(scores: torch.Tensor, alpha: float) -> float:
    """Finite-sample-corrected upper-(1 - α) quantile.

    Returns the ``k``-th smallest score, where
    ``k = ceil((n + 1)(1 - alpha))``. Returns ``+inf`` if ``k > n``
    (insufficient evidence for any finite threshold — the prediction set
    is the full label space).
    """
    n = scores.numel()
    if n == 0:
        return float("inf")
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        return float("inf")
    if k < 1:
        return float("-inf")
    sorted_scores, _ = torch.sort(scores.flatten())
    return float(sorted_scores[k - 1].item())


def _hamming_neighbours(mask: Tuple[bool, ...]) -> List[Tuple[bool, ...]]:
    """All masks at Hamming distance 1 from ``mask`` whose flipped bit
    still leaves at least one True (the all-False mask is not a valid
    subset)."""
    out: List[Tuple[bool, ...]] = []
    base = list(mask)
    for i in range(len(base)):
        flipped = base.copy()
        flipped[i] = not flipped[i]
        if any(flipped):
            out.append(tuple(flipped))
    return out


# ============================================================================
# MondrianCalibrator
# ============================================================================


class MondrianCalibrator:
    """Mondrian conformal calibrator partitioned by modality-presence mask.

    Constructor parameters
    ----------------------
    num_modalities : int
        ``M``. Used to validate mask shapes.
    num_classes : int
        ``K``. Used to validate score shapes (informational; the
        calibrator itself does not depend on K beyond shape checks).
    lambda_u : float
        Hybrid score weight (stored for reference / save-load
        round-trip; the calibrator does not apply ``compute_score`` —
        callers pass already-computed scores).
    alpha_target : float in (0, 1)
        Target miscoverage rate.
    min_subset_size_warn : int, default 50
        Warn if any per-subset calibration set has fewer points than
        this. Below this threshold, empirical quantile estimation
        becomes noisy.
    cluster_underpopulated_subsets : bool, default False
        If True, subsets with fewer than
        ``ceil(1 / alpha_target)`` calibration points are merged with
        their Hamming-distance-1 neighbours (themselves recursively
        eligible) and a joint quantile is computed.
        Note: clustering weakens the formal guarantee from
        group-conditional to cluster-conditional; the diagnostics
        returned by ``fit`` record which clusters were merged.

    Notes
    -----
    The minimum-points-for-guarantee threshold is
    ``ceil(1 / alpha_target)`` (the theoretical floor for any finite
    quantile to exist under the conformal correction). For
    ``alpha_target = 0.1`` this is 10. A subset with fewer than this
    many points and ``cluster_underpopulated_subsets=False`` will be
    fitted with ``+inf`` quantile (its predicted sets cover all classes)
    and a warning is issued.
    """

    def __init__(
        self,
        num_modalities: int,
        num_classes: int,
        lambda_u: float,
        alpha_target: float,
        min_subset_size_warn: int = 50,
        cluster_underpopulated_subsets: bool = False,
    ) -> None:
        if num_modalities < 1:
            raise ValueError(f"num_modalities must be >= 1, got {num_modalities}")
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}")
        if not 0.0 < alpha_target < 1.0:
            raise ValueError(f"alpha_target must be in (0, 1), got {alpha_target}")
        if min_subset_size_warn < 1:
            raise ValueError(
                f"min_subset_size_warn must be >= 1, got {min_subset_size_warn}"
            )

        self.num_modalities = int(num_modalities)
        self.num_classes = int(num_classes)
        self.lambda_u = float(lambda_u)
        self.alpha_target = float(alpha_target)
        self.min_subset_size_warn = int(min_subset_size_warn)
        self.cluster_underpopulated_subsets = bool(cluster_underpopulated_subsets)

        # Theoretical minimum subset size for a finite quantile under the
        # conformal correction:  ceil(1 / alpha) calibration points are
        # required for k = ceil((n+1)(1-alpha)) to be <= n.
        self.min_subset_size_for_guarantee = int(math.ceil(1.0 / self.alpha_target))

        # ----- Fitted state (populated by fit) -----
        self._fitted: bool = False
        self._quantiles: Dict[Tuple[bool, ...], float] = {}
        self._subset_counts: Dict[Tuple[bool, ...], int] = {}
        # Maps each base subset key -> the cluster key that owns its
        # quantile. With clustering disabled, every base subset maps to
        # itself.
        self._cluster_membership: Dict[Tuple[bool, ...], Tuple[bool, ...]] = {}
        # Records which raw subsets were merged into which cluster
        # (only populated when clustering is enabled).
        self._merge_log: Dict[Tuple[bool, ...], List[Tuple[bool, ...]]] = {}

    # ---------------------------------------------------------------- fit
    def fit(
        self,
        scores: torch.Tensor,
        masks: torch.Tensor,
    ) -> Dict:
        """Compute per-subset quantiles.

        Parameters
        ----------
        scores : Tensor of shape ``(N,)``
            True-label non-conformity scores on the calibration set
            (typically obtained by calling
            ``compute_score(combined_alpha=cal_alpha, labels_or_all_classes=cal_labels, ...)``).
        masks : BoolTensor of shape ``(N, M)``
            Per-sample modality-presence masks.

        Returns
        -------
        dict
            Diagnostic dictionary with keys:

            * ``"quantiles"`` — ``{subset_key: float}`` per-subset
              quantile lookup table (the same one stored internally).
            * ``"counts"`` — ``{subset_key: int}`` per-subset
              calibration size.
            * ``"underpopulated"`` — ``[subset_key, ...]`` subsets
              below the warning threshold.
            * ``"insufficient_for_guarantee"`` — ``[subset_key, ...]``
              subsets below ``min_subset_size_for_guarantee``.
            * ``"merged_into"`` — ``{cluster_key: [subset_key, ...]}``
              recording which subsets were clustered together (only
              non-empty when ``cluster_underpopulated_subsets=True``).
            * ``"alpha_target"`` — the target miscoverage (echoed for
              the consumer's convenience).
        """
        if scores.dim() != 1:
            raise ValueError(
                f"scores must have shape (N,), got {tuple(scores.shape)}"
            )
        if masks.dim() != 2 or masks.shape[-1] != self.num_modalities:
            raise ValueError(
                f"masks must have shape (N, {self.num_modalities}), "
                f"got {tuple(masks.shape)}"
            )
        if scores.shape[0] != masks.shape[0]:
            raise ValueError(
                f"scores and masks must have the same N: got "
                f"{scores.shape[0]} vs {masks.shape[0]}"
            )

        # ----- Partition the calibration set by mask. -----
        groups: Dict[Tuple[bool, ...], List[float]] = {}
        masks_bool = masks.to(torch.bool).cpu()
        scores_cpu = scores.detach().cpu()
        for i in range(scores_cpu.numel()):
            key = _mask_to_key(masks_bool[i])
            if not any(key):
                # All-absent mask: skip — there is no input to a
                # prediction with zero modalities.
                continue
            groups.setdefault(key, []).append(float(scores_cpu[i].item()))

        counts = {k: len(v) for k, v in groups.items()}
        underpopulated = [k for k, n in counts.items() if n < self.min_subset_size_warn]
        insufficient = [
            k for k, n in counts.items() if n < self.min_subset_size_for_guarantee
        ]

        # ----- Compute per-subset quantiles, optionally clustering -----
        quantiles: Dict[Tuple[bool, ...], float] = {}
        cluster_membership: Dict[Tuple[bool, ...], Tuple[bool, ...]] = {}
        merged_into: Dict[Tuple[bool, ...], List[Tuple[bool, ...]]] = {}

        if self.cluster_underpopulated_subsets and insufficient:
            # Greedy clustering: each insufficient subset joins one of
            # its Hamming-distance-1 neighbours and the two share a
            # quantile computed from their pooled scores. Subsets
            # already absorbed earlier in the pass are valid merge
            # targets.
            cluster_scores: Dict[Tuple[bool, ...], List[float]] = {
                k: list(v) for k, v in groups.items()
            }
            # Decide membership: well-populated subsets stay anchored
            # to themselves; insufficient subsets attach to the
            # best-populated neighbour, falling back to themselves.
            for k in groups:
                cluster_membership[k] = k  # default
            for k in insufficient:
                neighbours = _hamming_neighbours(k)
                neighbour_counts = {
                    n: len(cluster_scores.get(n, [])) for n in neighbours
                }
                # Prefer the neighbour with the most calibration points.
                viable = [(n, c) for n, c in neighbour_counts.items() if c > 0]
                if not viable:
                    # No populated neighbour — leave it standalone.
                    continue
                best_neighbour = max(viable, key=lambda nc: nc[1])[0]
                # Pool: best_neighbour absorbs k's scores.
                cluster_scores.setdefault(best_neighbour, []).extend(
                    cluster_scores.get(k, [])
                )
                cluster_membership[k] = best_neighbour
                merged_into.setdefault(best_neighbour, []).append(k)
            # Compute quantiles using the (possibly enlarged) pooled
            # scores at the cluster anchors.
            for k in groups:
                anchor = cluster_membership[k]
                pooled = torch.tensor(cluster_scores.get(anchor, []), dtype=torch.float32)
                quantiles[k] = _conformal_quantile(pooled, self.alpha_target)
            # Inform the user about each merge.
            for anchor, members in merged_into.items():
                warnings.warn(
                    f"MondrianCalibrator: subsets {members} have fewer than "
                    f"{self.min_subset_size_for_guarantee} calibration points and "
                    f"were merged into cluster anchored at {anchor}. The coverage "
                    f"guarantee for the merged subsets is now cluster-conditional, "
                    f"not group-conditional.",
                    stacklevel=2,
                )
        else:
            for k, v in groups.items():
                v_tensor = torch.tensor(v, dtype=torch.float32)
                quantiles[k] = _conformal_quantile(v_tensor, self.alpha_target)
                cluster_membership[k] = k
            if insufficient:
                warnings.warn(
                    f"MondrianCalibrator: subsets {insufficient} have fewer than "
                    f"{self.min_subset_size_for_guarantee} calibration points "
                    f"(theoretical minimum for the conformal guarantee at "
                    f"alpha={self.alpha_target}). Their quantiles are set to "
                    f"+inf (prediction sets cover all classes). Consider enabling "
                    f"cluster_underpopulated_subsets=True.",
                    stacklevel=2,
                )

        # Warn about merely-noisy (50 > n >= guarantee floor) subsets.
        noisy = [
            k for k in underpopulated
            if k not in insufficient
        ]
        if noisy:
            warnings.warn(
                f"MondrianCalibrator: subsets {noisy} have fewer than "
                f"{self.min_subset_size_warn} calibration points; the quantile "
                f"estimates may be noisy.",
                stacklevel=2,
            )

        # ----- Freeze fitted state. -----
        self._quantiles = quantiles
        self._subset_counts = counts
        self._cluster_membership = cluster_membership
        self._merge_log = merged_into
        self._fitted = True

        return {
            "quantiles": dict(quantiles),
            "counts": dict(counts),
            "underpopulated": list(underpopulated),
            "insufficient_for_guarantee": list(insufficient),
            "merged_into": {k: list(v) for k, v in merged_into.items()},
            "alpha_target": self.alpha_target,
        }

    # -------------------------------------------------------- predict_set
    def predict_set(
        self,
        per_class_scores: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Boolean prediction-set membership at the calibrated thresholds.

        Parameters
        ----------
        per_class_scores : Tensor of shape ``(B, K)``
            Non-conformity scores per class, typically obtained by
            ``compute_score(..., labels_or_all_classes='all', ...)``.
        mask : BoolTensor of shape ``(B, M)``
            Per-sample modality-presence mask. Each row's mask selects
            the quantile from the fitted lookup table.

        Returns
        -------
        BoolTensor of shape ``(B, K)``
            Entry ``[b, k]`` is ``True`` iff
            ``per_class_scores[b, k] <= q_{s_b}``.
        """
        if not self._fitted:
            raise RuntimeError(
                "MondrianCalibrator: predict_set called before fit. Call fit() first."
            )
        if per_class_scores.dim() != 2 or per_class_scores.shape[-1] != self.num_classes:
            raise ValueError(
                f"per_class_scores must have shape (B, {self.num_classes}), "
                f"got {tuple(per_class_scores.shape)}"
            )
        if mask.dim() != 2 or mask.shape[-1] != self.num_modalities:
            raise ValueError(
                f"mask must have shape (B, {self.num_modalities}), "
                f"got {tuple(mask.shape)}"
            )
        if per_class_scores.shape[0] != mask.shape[0]:
            raise ValueError(
                f"per_class_scores and mask must have the same B: got "
                f"{per_class_scores.shape[0]} vs {mask.shape[0]}"
            )

        B = per_class_scores.shape[0]
        mask_bool = mask.to(torch.bool).cpu()
        q_per_sample = torch.empty(
            B, dtype=per_class_scores.dtype, device=per_class_scores.device
        )
        unseen: List[Tuple[bool, ...]] = []
        for b in range(B):
            key = _mask_to_key(mask_bool[b])
            if key in self._quantiles:
                q_per_sample[b] = self._quantiles[key]
            else:
                # Unknown mask at inference — be conservative and
                # include every class (q = +inf). The user is warned
                # once per call.
                q_per_sample[b] = float("inf")
                unseen.append(key)
        if unseen:
            uniq = sorted(set(unseen))
            warnings.warn(
                f"MondrianCalibrator.predict_set: encountered masks not seen "
                f"during fit: {uniq[:5]}{'...' if len(uniq) > 5 else ''}. "
                f"Returning conservative (full-label-space) prediction sets "
                f"for those rows.",
                stacklevel=2,
            )

        return per_class_scores <= q_per_sample.unsqueeze(-1)

    # ----------------------------------------------------- coverage_report
    def coverage_report(
        self,
        per_class_scores: torch.Tensor,
        masks: torch.Tensor,
        labels: torch.Tensor,
    ) -> Dict:
        """Per-subset and marginal coverage rates and average set sizes.

        Parameters
        ----------
        per_class_scores : Tensor of shape ``(N, K)``
            Per-class scores on the test set.
        masks : BoolTensor of shape ``(N, M)``
            Per-sample test-time masks.
        labels : LongTensor of shape ``(N,)``
            True class indices.

        Returns
        -------
        dict with keys:
            * ``"per_subset_coverage"`` — ``{subset_key: float}``
            * ``"per_subset_avg_set_size"`` — ``{subset_key: float}``
            * ``"per_subset_count"`` — ``{subset_key: int}``
            * ``"marginal_coverage"`` — float
            * ``"marginal_avg_set_size"`` — float
            * ``"alpha_target"`` — float (echoed)
        """
        if not self._fitted:
            raise RuntimeError(
                "MondrianCalibrator: coverage_report called before fit."
            )
        if labels.shape[0] != per_class_scores.shape[0]:
            raise ValueError(
                f"labels and per_class_scores must have the same N: got "
                f"{labels.shape[0]} vs {per_class_scores.shape[0]}"
            )

        sets = self.predict_set(per_class_scores, masks)         # (N, K) bool
        set_size = sets.to(torch.int64).sum(dim=-1)              # (N,)
        in_set = sets.gather(1, labels.long().unsqueeze(-1)).squeeze(-1)  # (N,) bool

        masks_bool = masks.to(torch.bool).cpu()
        per_subset_cov: Dict[Tuple[bool, ...], float] = {}
        per_subset_sz: Dict[Tuple[bool, ...], float] = {}
        per_subset_n: Dict[Tuple[bool, ...], int] = {}
        groups: Dict[Tuple[bool, ...], List[int]] = {}
        for n in range(masks_bool.shape[0]):
            key = _mask_to_key(masks_bool[n])
            groups.setdefault(key, []).append(n)
        for key, idxs in groups.items():
            idx_tensor = torch.tensor(idxs, dtype=torch.long)
            per_subset_cov[key] = float(in_set[idx_tensor].float().mean().item())
            per_subset_sz[key] = float(set_size[idx_tensor].float().mean().item())
            per_subset_n[key] = len(idxs)

        marginal_cov = float(in_set.float().mean().item())
        marginal_sz = float(set_size.float().mean().item())

        return {
            "per_subset_coverage": per_subset_cov,
            "per_subset_avg_set_size": per_subset_sz,
            "per_subset_count": per_subset_n,
            "marginal_coverage": marginal_cov,
            "marginal_avg_set_size": marginal_sz,
            "alpha_target": self.alpha_target,
        }

    # ----------------------------------------------------- save / load
    def save(self, path: Union[str, Path]) -> None:
        """Serialise the fitted state to disk.

        Saves quantile table, subset counts, cluster membership, merge
        log, and constructor parameters needed to reinstate the
        calibrator. Uses ``torch.save`` for consistency with the rest
        of the codebase.
        """
        if not self._fitted:
            raise RuntimeError("MondrianCalibrator: save called before fit.")
        payload = {
            "num_modalities": self.num_modalities,
            "num_classes": self.num_classes,
            "lambda_u": self.lambda_u,
            "alpha_target": self.alpha_target,
            "min_subset_size_warn": self.min_subset_size_warn,
            "cluster_underpopulated_subsets": self.cluster_underpopulated_subsets,
            "quantiles": self._quantiles,
            "subset_counts": self._subset_counts,
            "cluster_membership": self._cluster_membership,
            "merge_log": self._merge_log,
            "schema_version": 1,
        }
        torch.save(payload, str(path))

    def load(self, path: Union[str, Path]) -> None:
        """Restore fitted state from disk written by :meth:`save`.

        Validates that constructor parameters match (``num_modalities``,
        ``num_classes``, ``alpha_target``); mismatches raise. Other
        configuration (``lambda_u``, ``cluster_underpopulated_subsets``,
        ``min_subset_size_warn``) is restored from the file, overwriting
        whatever was supplied to the constructor of the loading
        instance.
        """
        payload = torch.load(str(path), weights_only=False)
        if payload.get("schema_version") != 1:
            raise ValueError(
                f"Unsupported MondrianCalibrator schema version: "
                f"{payload.get('schema_version')!r}"
            )
        for k in ("num_modalities", "num_classes", "alpha_target"):
            if getattr(self, k) != payload[k]:
                raise ValueError(
                    f"load: mismatch on {k!r}: calibrator has {getattr(self, k)!r}, "
                    f"file has {payload[k]!r}"
                )
        self.lambda_u = float(payload["lambda_u"])
        self.min_subset_size_warn = int(payload["min_subset_size_warn"])
        self.cluster_underpopulated_subsets = bool(
            payload["cluster_underpopulated_subsets"]
        )
        self._quantiles = dict(payload["quantiles"])
        self._subset_counts = dict(payload["subset_counts"])
        self._cluster_membership = dict(payload["cluster_membership"])
        self._merge_log = {k: list(v) for k, v in payload["merge_log"].items()}
        self._fitted = True

    # ----------------------------------------------------- introspection
    @property
    def fitted(self) -> bool:
        """``True`` iff :meth:`fit` (or :meth:`load`) has been called."""
        return self._fitted

    @property
    def quantiles(self) -> Dict[Tuple[bool, ...], float]:
        """Read-only view of the fitted per-subset quantile table."""
        return dict(self._quantiles)

    @property
    def subset_counts(self) -> Dict[Tuple[bool, ...], int]:
        """Read-only view of per-subset calibration sizes (post-fit)."""
        return dict(self._subset_counts)
