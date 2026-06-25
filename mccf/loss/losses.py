"""Loss functions for MCCF — Module 6.

This module implements the four loss components used to train MCCF, and a
composite ``TotalLoss`` ``nn.Module`` that combines them with configurable
weights and a KL-annealing schedule.

Loss components
---------------
1. ``edl_loss`` — Evidential Deep Learning loss (Han et al., 2023, "Trusted
   Multi-View Classification"). Per-sample loss is
   :math:`\\sum_k [(y_k - \\pi_k)^2 + \\pi_k(1-\\pi_k)/(S+1)]`, where
   :math:`\\pi_k = \\alpha_k / S` and :math:`S = \\sum_k \\alpha_k`. Reduction
   is mean over the batch.

2. ``kl_to_uniform`` — KL divergence of the *adjusted* Dirichlet
   :math:`\\text{Dir}(\\tilde{\\alpha})` to the uniform Dirichlet
   :math:`\\text{Dir}(\\mathbf{1})`, where
   :math:`\\tilde{\\alpha} = y + (1-y) \\odot \\alpha`. Penalises evidence
   on incorrect classes while leaving correct-class evidence unpenalised
   (Sensoy et al., 2018). Reduction is mean over the batch.

3. ``conftr_set_size_penalty`` — ConfTr-style differentiable conformal
   set-size objective (Stutz et al., 2022). The mini-batch is split
   deterministically 50/50 into a calibration half (used to compute an
   approximate quantile of the true-label non-conformity scores) and a
   prediction half (on which a smooth-sigmoid set size at that threshold
   is computed). The loss is the mean soft set size on the prediction
   half.

4. ``aux_reconstruction_loss`` — Auxiliary modality-reconstruction loss
   (the :math:`\\mathcal{L}_{\\text{div}}` term in the paper). Encourages
   the MBT bottleneck to retain modality-specific information by
   requiring small linear heads to predict each present modality's
   embedding from the bottleneck. Absent modalities are excluded from
   the mean.

Numerical stability
-------------------
``edl_loss`` and ``kl_to_uniform`` use ``torch.special.digamma`` and
``torch.special.gammaln`` per the specification (§6.4), avoiding any
manual log-Γ or ψ approximations.

ConfTr smooth sort
------------------
The spec (§6.4) calls for a smooth-sort operator or an equivalent
differentiable approximation, not a hard quantile. ``torch.quantile``
with linear interpolation is differentiable through the two neighbouring
order statistics and is the implementation choice here; the
internal helper ``_set_size_at_threshold`` is factored out so that
Test 6 can substitute a hard step function and verify the soft objective
reduces to the empirical mean set size in the hard-sigmoid limit.

Reduction
---------
The spec's display formulas use :math:`\\sum_i` over samples; for
batch-size-invariant training gradients, the implementation here uses
``.mean()`` instead of ``.sum()``. This matches the convention in both
Sensoy et al. (2018) and Han et al. (2023) and is consistent with the
"per sample" framing of the validation tests in §6.6.
"""

from __future__ import annotations

from typing import Callable, Dict, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# Pure functions
# ============================================================================


def edl_loss(
    alpha: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
) -> torch.Tensor:
    """Evidential Deep Learning loss (TMC / Sensoy formulation).

    Computes the closed-form Bayes-risk objective

    .. math::
        \\mathcal{L}_{\\text{EDL}}
        = \\frac{1}{B} \\sum_i \\sum_k
            \\Bigl[(y_{ik} - \\pi_{ik})^2 + \\pi_{ik}(1 - \\pi_{ik}) / (S_i + 1)\\Bigr]

    where :math:`\\pi_{ik} = \\alpha_{ik} / S_i` and :math:`S_i = \\sum_k \\alpha_{ik}`.
    The first term is the squared error between the one-hot label and the
    Dirichlet mean; the second term is the marginal variance of the class
    probability under the Dirichlet posterior.

    Parameters
    ----------
    alpha : Tensor of shape ``(B, K)``
        Strictly positive Dirichlet parameter, typically the *combined*
        alpha produced by Module 5 (Dempster-Shafer fusion).
    labels : LongTensor of shape ``(B,)``
        Integer class indices in ``[0, K)``.
    num_classes : int
        ``K`` — used for one-hot encoding and shape checks.

    Returns
    -------
    Tensor (scalar)
        Mean per-sample loss over the batch.

    Notes
    -----
    For the uniform-Dirichlet case (``alpha == 1``), the analytic per-sample
    loss is :math:`(K-1)(K+2) / (K(K+1))` — verified in Test 2.
    """
    if alpha.dim() != 2 or alpha.shape[-1] != num_classes:
        raise ValueError(
            f"edl_loss: alpha must have shape (B, {num_classes}), got {tuple(alpha.shape)}"
        )
    if labels.dim() != 1 or labels.shape[0] != alpha.shape[0]:
        raise ValueError(
            f"edl_loss: labels must have shape ({alpha.shape[0]},), got {tuple(labels.shape)}"
        )

    y = F.one_hot(labels.long(), num_classes=num_classes).to(alpha.dtype)  # (B, K)
    S = alpha.sum(dim=-1, keepdim=True)  # (B, 1)
    pi = alpha / S  # (B, K) — Dirichlet mean
    # Per-class Dirichlet marginal variance:
    #   Var(p_k) = α_k (S - α_k) / (S^2 (S+1)) = π_k (1 - π_k) / (S + 1)
    var = pi * (1.0 - pi) / (S + 1.0)  # (B, K)

    per_class = (y - pi).pow(2) + var  # (B, K)
    per_sample = per_class.sum(dim=-1)  # (B,)
    return per_sample.mean()


def kl_to_uniform(
    alpha: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
) -> torch.Tensor:
    """KL divergence of the *adjusted* Dirichlet to the uniform Dirichlet.

    The adjusted parameter is
    :math:`\\tilde{\\alpha} = y + (1 - y) \\odot \\alpha`, which sets the
    correct-class component to 1 (no penalty) while leaving incorrect-class
    evidence intact (penalised by the KL).

    .. math::
        \\mathcal{L}_{\\text{KL}}
        = \\frac{1}{B} \\sum_i \\mathrm{KL}\\bigl[\\text{Dir}(\\tilde{\\alpha}_i) \\,\\|\\, \\text{Dir}(\\mathbf{1})\\bigr]

    Closed form (with :math:`\\beta = \\mathbf{1}`, so ``lgamma(beta) = 0``
    and ``sum(beta) = K``):

    .. math::
        \\mathrm{KL} = \\ln \\Gamma(S_{\\tilde{\\alpha}}) - \\ln \\Gamma(K)
            - \\sum_k \\ln \\Gamma(\\tilde{\\alpha}_k)
            + \\sum_k (\\tilde{\\alpha}_k - 1)\\bigl(\\psi(\\tilde{\\alpha}_k) - \\psi(S_{\\tilde{\\alpha}})\\bigr)

    Parameters
    ----------
    alpha : Tensor of shape ``(B, K)``
        Strictly positive Dirichlet parameter (combined alpha).
    labels : LongTensor of shape ``(B,)``
        Integer class indices.
    num_classes : int
        ``K``.

    Returns
    -------
    Tensor (scalar)
        Mean per-sample KL over the batch. Exactly zero iff every adjusted
        :math:`\\tilde{\\alpha}_i` equals the all-ones vector.
    """
    if alpha.dim() != 2 or alpha.shape[-1] != num_classes:
        raise ValueError(
            f"kl_to_uniform: alpha must have shape (B, {num_classes}), got {tuple(alpha.shape)}"
        )
    if labels.dim() != 1 or labels.shape[0] != alpha.shape[0]:
        raise ValueError(
            f"kl_to_uniform: labels must have shape ({alpha.shape[0]},), got {tuple(labels.shape)}"
        )

    y = F.one_hot(labels.long(), num_classes=num_classes).to(alpha.dtype)  # (B, K)
    alpha_tilde = y + (1.0 - y) * alpha  # (B, K)

    S_tilde = alpha_tilde.sum(dim=-1, keepdim=True)  # (B, 1)
    K = float(num_classes)

    # Each term shape (B, 1) or (B, K)
    log_gamma_S = torch.special.gammaln(S_tilde.squeeze(-1))  # (B,)
    log_gamma_K = torch.lgamma(torch.tensor(K, dtype=alpha.dtype, device=alpha.device))
    sum_log_gamma_alpha = torch.special.gammaln(alpha_tilde).sum(dim=-1)  # (B,)

    digamma_alpha = torch.special.digamma(alpha_tilde)  # (B, K)
    digamma_S = torch.special.digamma(S_tilde)  # (B, 1)
    cross_term = ((alpha_tilde - 1.0) * (digamma_alpha - digamma_S)).sum(dim=-1)  # (B,)

    per_sample = log_gamma_S - log_gamma_K - sum_log_gamma_alpha + cross_term  # (B,)
    return per_sample.mean()


# ---------------------------------------------------------------------------
# ConfTr — set-size penalty
# ---------------------------------------------------------------------------


def _set_size_at_threshold(
    scores_pred: torch.Tensor,
    q: torch.Tensor,
    threshold_fn: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Compute (soft) prediction set sizes at threshold ``q``.

    A class is *included* in the set if its score is ≤ ``q``. With the
    soft sigmoid :math:`\\sigma((q - r)/T)` this is a smooth relaxation;
    with a hard step :math:`\\mathbf{1}[q - r \\geq 0]` (i.e. ``(scores ≤ q)``)
    it reduces to the exact set size.

    Parameters
    ----------
    scores_pred : Tensor of shape ``(B_pred, K)``
        Non-conformity scores for the prediction half of the batch.
    q : scalar Tensor
        Threshold (typically an approximate quantile of the calibration-half
        true-label scores).
    threshold_fn : callable
        Maps a tensor of margins ``q - score`` to inclusion weights in
        ``[0, 1]``. Default in :func:`conftr_set_size_penalty` is
        ``sigmoid(margin / T)``.

    Returns
    -------
    Tensor of shape ``(B_pred,)``
        Per-sample (soft) set size.
    """
    margins = q - scores_pred
    return threshold_fn(margins).sum(dim=-1)


def conftr_set_size_penalty(
    scores: torch.Tensor,
    labels: torch.Tensor,
    alpha_target: float,
    temperature: float,
) -> torch.Tensor:
    """ConfTr-style differentiable conformal set-size penalty (Stutz et al., 2022).

    The mini-batch is split deterministically 50/50: the first half is the
    *calibration half*, the second half is the *prediction half*. On the
    calibration half, an approximate :math:`(1 - \\alpha_{\\text{target}})`
    quantile of the true-class scores is computed (differentiably via
    ``torch.quantile``'s linear interpolation). On the prediction half,
    the soft set size at that threshold is computed and averaged.

    Parameters
    ----------
    scores : Tensor of shape ``(B, K)``
        Non-conformity scores ``r(x, y) = 1 - π_y + λ u`` per class per
        sample (produced by Module 7's ``compute_score`` with
        ``labels_or_all_classes='all'``).
    labels : LongTensor of shape ``(B,)``
        Integer class indices; used only to index into the calibration-half
        true-class scores.
    alpha_target : float in (0, 1)
        Target miscoverage rate. The quantile is at level
        ``1 - alpha_target``.
    temperature : float, > 0
        Sigmoid temperature controlling the smoothness of the set-size
        approximation. Smaller values are closer to the hard set size but
        produce sharper gradients near the threshold.

    Returns
    -------
    Tensor (scalar)
        Mean soft set size on the prediction half. Requires gradients
        with respect to ``scores`` (and through them, the model parameters
        that produced the alphas).

    Notes
    -----
    The 50/50 split is deterministic given the batch (first half / second
    half) — this is important because randomising the split *within* a
    mini-batch would inject gradient noise. Stochastic variation across
    batches is provided by the data loader's shuffling.

    Edge case: a batch of size 1 cannot be split (calibration half would
    be empty). The function returns ``0.0`` in that case.
    """
    if not 0.0 < alpha_target < 1.0:
        raise ValueError(f"alpha_target must be in (0, 1), got {alpha_target}")
    if temperature <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    if scores.dim() != 2:
        raise ValueError(
            f"scores must have shape (B, K), got {tuple(scores.shape)}"
        )
    if labels.dim() != 1 or labels.shape[0] != scores.shape[0]:
        raise ValueError(
            f"labels must have shape ({scores.shape[0]},), got {tuple(labels.shape)}"
        )

    B = scores.shape[0]
    if B < 2:
        # Degenerate: can't split. Return a connected zero so the graph survives.
        return scores.sum() * 0.0

    half = B // 2
    scores_cal = scores[:half]      # (half, K)
    labels_cal = labels[:half]      # (half,)
    scores_pred = scores[half:]     # (B - half, K)

    # True-class non-conformity scores on the calibration half.
    cal_true_scores = scores_cal.gather(1, labels_cal.long().unsqueeze(-1)).squeeze(-1)  # (half,)

    # Approximate (1 - α)-quantile via linear interpolation (differentiable).
    # NOTE: This is the smooth-quantile choice flagged in the module docstring —
    # equivalent in spirit to Stutz et al.'s smooth-sort operator at the level of
    # what ConfTr requires (gradient flow through the threshold).
    q = torch.quantile(cal_true_scores, q=1.0 - alpha_target)  # scalar

    sigmoid_T = lambda m: torch.sigmoid(m / temperature)
    soft_sizes = _set_size_at_threshold(scores_pred, q, sigmoid_T)  # (B - half,)
    return soft_sizes.mean()


# ---------------------------------------------------------------------------
# Auxiliary modality-reconstruction loss
# ---------------------------------------------------------------------------


def aux_reconstruction_loss(
    bottleneck_repr: torch.Tensor,
    per_modality_embeddings: torch.Tensor,
    presence_mask: torch.Tensor,
    reconstruction_heads: nn.ModuleList,
) -> torch.Tensor:
    """Auxiliary modality-reconstruction regulariser (the :math:`\\mathcal{L}_{\\text{div}}` term).

    For each *present* modality :math:`m`, the corresponding reconstruction
    head predicts modality :math:`m`'s pre-fusion embedding from the
    bottleneck representation. The loss is the mean squared error
    averaged over present (sample, modality) pairs. Absent modalities are
    excluded from the average.

    Parameters
    ----------
    bottleneck_repr : Tensor of shape ``(B, d)``
        The MBT bottleneck representation (e.g. mean of the bottleneck
        tokens) — see Module 3.
    per_modality_embeddings : Tensor of shape ``(B, M, d)``
        Pre-fusion per-modality embeddings produced by Module 2.
    presence_mask : BoolTensor of shape ``(B, M)``
        Binary modality-presence mask.
    reconstruction_heads : nn.ModuleList of length M
        Each entry an ``nn.Linear(d, d)`` (or similar) instantiated by the
        training harness (Module 8) so its parameters can be added to the
        optimiser.

    Returns
    -------
    Tensor (scalar)
        Mean MSE over present (sample, modality) pairs. Returns ``0.0``
        (connected to the graph) if no modality is present in any sample.
    """
    if per_modality_embeddings.dim() != 3:
        raise ValueError(
            f"per_modality_embeddings must have shape (B, M, d), got {tuple(per_modality_embeddings.shape)}"
        )
    B, M, d = per_modality_embeddings.shape
    if bottleneck_repr.shape != (B, d):
        raise ValueError(
            f"bottleneck_repr must have shape ({B}, {d}), got {tuple(bottleneck_repr.shape)}"
        )
    if presence_mask.shape != (B, M):
        raise ValueError(
            f"presence_mask must have shape ({B}, {M}), got {tuple(presence_mask.shape)}"
        )
    if len(reconstruction_heads) != M:
        raise ValueError(
            f"reconstruction_heads must have length M={M}, got {len(reconstruction_heads)}"
        )

    mask_f = presence_mask.to(bottleneck_repr.dtype)  # (B, M)
    total_count = mask_f.sum()

    if total_count.item() == 0:
        # Keep the result in the computation graph so .backward() is safe.
        return bottleneck_repr.sum() * 0.0

    total_loss = bottleneck_repr.new_zeros(())
    for m, head in enumerate(reconstruction_heads):
        predicted = head(bottleneck_repr)               # (B, d)
        target = per_modality_embeddings[:, m]          # (B, d)
        mse_per_sample = (predicted - target).pow(2).mean(dim=-1)  # (B,) mean over d
        total_loss = total_loss + (mse_per_sample * mask_f[:, m]).sum()

    return total_loss / total_count


# ============================================================================
# Composite — TotalLoss
# ============================================================================


class TotalLoss(nn.Module):
    """Weighted sum of the four MCCF loss components with KL annealing.

    Computes

    .. math::
        \\mathcal{L}(t)
        = \\mathcal{L}_{\\text{EDL}}
        + \\lambda_{\\text{KL}}(t) \\cdot \\mathcal{L}_{\\text{KL}}
        + \\mathbf{1}[\\text{use\\_conftr}] \\cdot \\lambda_{\\text{set}} \\cdot \\mathcal{L}_{\\text{set}}
        + \\lambda_{\\text{div}} \\cdot \\mathcal{L}_{\\text{div}}

    where :math:`\\lambda_{\\text{KL}}(t) = \\min(1, t / T_{\\text{anneal}}) \\cdot \\lambda_{\\text{KL,max}}`.

    Parameters
    ----------
    lambda_kl_max : float, default 1.0
        Maximum KL weight after annealing completes.
    lambda_set : float, default 0.01
        Weight on the ConfTr set-size penalty. The spec recommends a
        small value to avoid destabilising training.
    lambda_div : float, default 0.1
        Weight on the auxiliary modality-reconstruction loss.
    annealing_length : int, default 10
        Number of epochs over which the KL weight ramps linearly from 0
        to ``lambda_kl_max``.
    alpha_target : float, default 0.1
        Target miscoverage for the ConfTr penalty.
    temperature : float, default 1.0
        Sigmoid temperature for the ConfTr penalty.
    use_conftr : bool, default False
        Whether to include the ConfTr penalty. When ``False`` the set
        component is exactly zero and contributes no gradient signal.

    Forward inputs
    --------------
    A dict with the following keys (all tensors must share a device):

    - ``"combined_alpha"`` — Tensor ``(B, K)``: from Module 5.
    - ``"per_modality_alpha"`` — Tensor ``(B, M, K)``: from Module 4.
      Accepted for forward-compatibility; not used by the current
      loss components.
    - ``"scores"`` — Tensor ``(B, K)``: non-conformity scores per class,
      from Module 7's ``compute_score`` with ``labels_or_all_classes='all'``.
      Only consumed when ``use_conftr=True``; may be ``None`` otherwise.
    - ``"labels"`` — LongTensor ``(B,)``: integer class indices.
    - ``"bottleneck_repr"`` — Tensor ``(B, d)``: MBT bottleneck output.
    - ``"per_modality_embeddings"`` — Tensor ``(B, M, d)``: pre-fusion
      per-modality embeddings.
    - ``"presence_mask"`` — BoolTensor ``(B, M)``.
    - ``"reconstruction_heads"`` — ``nn.ModuleList`` of M linear heads
      owned by the training harness.
    - ``"epoch"`` — int: current epoch (0-indexed), used only for KL
      annealing.

    Forward output
    --------------
    A dict with keys:

    - ``"total"`` — scalar Tensor: the weighted total loss.
    - ``"edl"``, ``"kl"``, ``"set"``, ``"div"`` — scalar Tensors of each
      component (post-weighting for ``set`` and ``div``; the KL term
      reported here is the *un-weighted* :math:`\\mathcal{L}_{\\text{KL}}`,
      with the schedule reported separately as ``lambda_kl``, so log
      consumers can plot raw KL alongside the schedule).
    - ``"lambda_kl"`` — scalar Tensor: the current annealed KL weight.

    Notes
    -----
    The reported ``edl``, ``kl``, ``set``, ``div`` values are useful for
    logging (Module 8). Set ``set`` is *unweighted* internally for clean
    logging too; we publish ``edl`` and ``kl`` raw and report ``set`` and
    ``div`` raw as well, since multiplying for logging is trivial in the
    consumer.
    """

    def __init__(
        self,
        lambda_kl_max: float = 1.0,
        lambda_set: float = 0.01,
        lambda_div: float = 0.1,
        annealing_length: int = 10,
        alpha_target: float = 0.1,
        temperature: float = 1.0,
        use_conftr: bool = False,
    ) -> None:
        super().__init__()
        if annealing_length <= 0:
            raise ValueError(f"annealing_length must be positive, got {annealing_length}")
        if not 0.0 < alpha_target < 1.0:
            raise ValueError(f"alpha_target must be in (0, 1), got {alpha_target}")
        if temperature <= 0.0:
            raise ValueError(f"temperature must be positive, got {temperature}")
        self.lambda_kl_max = float(lambda_kl_max)
        self.lambda_set = float(lambda_set)
        self.lambda_div = float(lambda_div)
        self.annealing_length = int(annealing_length)
        self.alpha_target = float(alpha_target)
        self.temperature = float(temperature)
        self.use_conftr = bool(use_conftr)

    def kl_schedule(self, epoch: Union[int, float]) -> float:
        """Annealed KL weight at the given epoch.

        :math:`\\lambda_{\\text{KL}}(t) = \\min(1, t / T_{\\text{anneal}})
        \\cdot \\lambda_{\\text{KL,max}}`.
        """
        ratio = min(1.0, max(0.0, float(epoch) / float(self.annealing_length)))
        return ratio * self.lambda_kl_max

    def forward(self, inputs: Dict) -> Dict[str, torch.Tensor]:
        # ----- Unpack inputs -----
        combined_alpha = inputs["combined_alpha"]          # (B, K)
        labels = inputs["labels"]                          # (B,)
        bottleneck_repr = inputs["bottleneck_repr"]        # (B, d)
        per_modality_embeddings = inputs["per_modality_embeddings"]  # (B, M, d)
        presence_mask = inputs["presence_mask"]            # (B, M)
        reconstruction_heads = inputs["reconstruction_heads"]
        epoch = inputs["epoch"]

        # per_modality_alpha is accepted but unused — kept in the signature
        # for forward-compatibility with future loss components that may
        # condition on per-modality vacuity.
        _ = inputs.get("per_modality_alpha")

        K = combined_alpha.shape[-1]
        device = combined_alpha.device
        dtype = combined_alpha.dtype

        # ----- EDL -----
        loss_edl = edl_loss(combined_alpha, labels, num_classes=K)

        # ----- KL (raw, un-weighted) -----
        loss_kl = kl_to_uniform(combined_alpha, labels, num_classes=K)

        # ----- ConfTr set-size penalty (optional) -----
        if self.use_conftr:
            scores = inputs.get("scores")
            if scores is None:
                raise ValueError(
                    "TotalLoss: use_conftr=True but 'scores' was not provided in inputs"
                )
            loss_set = conftr_set_size_penalty(
                scores,
                labels,
                alpha_target=self.alpha_target,
                temperature=self.temperature,
            )
        else:
            # Exactly zero, but connected to the graph (Test 10).
            loss_set = combined_alpha.sum() * 0.0

        # ----- Auxiliary reconstruction -----
        loss_div = aux_reconstruction_loss(
            bottleneck_repr,
            per_modality_embeddings,
            presence_mask,
            reconstruction_heads,
        )

        # ----- Anneal & combine -----
        lambda_kl = self.kl_schedule(epoch)
        total = (
            loss_edl
            + lambda_kl * loss_kl
            + self.lambda_set * loss_set
            + self.lambda_div * loss_div
        )

        return {
            "total": total,
            "edl": loss_edl.detach(),
            "kl": loss_kl.detach(),
            "set": loss_set.detach(),
            "div": loss_div.detach(),
            "lambda_kl": torch.tensor(lambda_kl, device=device, dtype=dtype),
        }
