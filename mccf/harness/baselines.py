"""Baseline methods for comparison with MCCF (spec §8.2).

Each baseline is a self-contained function that consumes the same data
loaders as the main MCCF pipeline but instantiates an independent
model and calibration procedure. This isolation keeps the comparisons
honest (spec §8.4: "Baseline isolation").

Implemented in this initial harness
-----------------------------------
* :func:`run_mbt_temperature` — MBT + softmax head, temperature scaling
  on calibration. Reports top-1 accuracy and calibrated NLL.
* :func:`run_mbt_split_cp` — MBT + softmax head + post-hoc *marginal*
  split conformal (no Mondrian). Demonstrates the failure mode that
  MCCF addresses: full-modality coverage hits the target, but
  partial-modality coverage drops.
* :func:`run_tmc` — MBT + evidential heads + Dempster-Shafer combiner
  (the MCCF model architecture) but **no** conformal calibration. The
  point prediction is the Dirichlet MAP; no prediction-set guarantee.
* :func:`run_mccf_no_conftr` — full MCCF with ``use_conftr=False``
  throughout training. Same Mondrian calibration as MCCF. Isolates
  the contribution of the ConfTr training penalty.

Deferred
--------
* ``shaspec_cp`` — ShaSpec (Wang et al. 2023) has a substantially
  different shared/specific feature-extraction architecture that
  warrants its own module. :func:`run_shaspec_cp` raises
  :class:`NotImplementedError` with a pointer to the upstream paper.
* ``cpmda_nested`` — CP-MDA-Nested (Zaffran et al. 2023) is a
  specialised nested-quantile conformal method for missing data;
  faithful implementation is non-trivial. :func:`run_cpmda_nested`
  raises :class:`NotImplementedError`.

Both deferred baselines can be added without changing the harness
interface — :meth:`MCCFTrainer.run_baseline` looks them up by name and
forwards to the relevant function here.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# Names supported by :meth:`MCCFTrainer.run_baseline`.
SUPPORTED_BASELINES = {
    "mbt_temperature",
    "mbt_split_cp",
    "tmc",
    "mccf_no_conftr",
    "shaspec_cp",       # deferred
    "cpmda_nested",     # deferred
}


# ---------------------------------------------------------------------------
# Helper: softmax head wrapper for the MBT backbone
# ---------------------------------------------------------------------------


class _MBTSoftmaxHead(nn.Module):
    """MBT backbone + a single linear classification head on the global
    representation. Used as the architecture for ``mbt_temperature``
    and ``mbt_split_cp`` baselines."""

    def __init__(self, mbt: nn.Module, embedding_dim: int, num_classes: int) -> None:
        super().__init__()
        self.mbt = mbt
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(
        self, embeddings: torch.Tensor, presence_mask: torch.Tensor
    ) -> torch.Tensor:
        reprs = self.mbt(embeddings, presence_mask)
        return self.classifier(reprs["global"])  # (B, K) logits


# ---------------------------------------------------------------------------
# Helper: train a generic supervised model
# ---------------------------------------------------------------------------


def _train_supervised(
    encoder_bank: nn.Module,
    model: nn.Module,
    train_loader: Any,
    sampler: Any,
    num_epochs: int,
    learning_rate: float,
    weight_decay: float,
    p_mod: float,
    device: torch.device,
) -> Dict[str, List[float]]:
    """Train ``model`` and ``encoder_bank`` jointly with cross-entropy.

    The encoder bank is shared with the main MCCF pipeline but cloned
    here to keep baseline isolation honest.
    """
    optimiser = torch.optim.AdamW(
        list(encoder_bank.parameters()) + list(model.parameters()),
        lr=learning_rate, weight_decay=weight_decay,
    )
    history: Dict[str, List[float]] = {"loss": []}
    encoder_bank.to(device).train()
    model.to(device).train()
    for epoch in range(num_epochs):
        running = 0.0
        n_batches = 0
        for batch in train_loader:
            B = batch["label"].shape[0]
            modalities = {k: v.to(device) for k, v in batch["modalities"].items()}
            presence_natural = batch["presence_mask"].to(device)
            labels = batch["label"].to(device)
            dropout = sampler.sample(batch_size=B, mode="bernoulli").to(device)
            presence = presence_natural & dropout
            bad = ~presence.any(dim=1)
            if bad.any():
                presence[bad] = presence_natural[bad]

            embeddings = encoder_bank(modalities, presence)
            logits = model(embeddings, presence)
            loss = F.cross_entropy(logits, labels.long())
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            running += float(loss.item())
            n_batches += 1
        history["loss"].append(running / max(n_batches, 1))
    return history


# ---------------------------------------------------------------------------
# Baseline: MBT + temperature scaling
# ---------------------------------------------------------------------------


def run_mbt_temperature(
    encoder_bank: nn.Module,
    mbt_factory: Any,            # callable: () -> nn.Module
    bank_factory: Any,           # callable: () -> nn.Module (independent bank)
    sampler: Any,
    train_loader: Any,
    cal_loader: Any,
    test_loader: Any,
    num_classes: int,
    embedding_dim: int,
    num_epochs: int,
    learning_rate: float,
    weight_decay: float,
    p_mod: float,
    device: torch.device,
) -> Dict[str, Any]:
    """MBT + cross-entropy training + temperature scaling on calibration.

    Returns top-1 test accuracy, marginal NLL pre- and post-temperature
    scaling, and the fitted temperature.
    """
    # Independent bank (spec §8.4 — Baseline isolation).
    bank = bank_factory()
    mbt = mbt_factory()
    model = _MBTSoftmaxHead(mbt, embedding_dim=embedding_dim, num_classes=num_classes)

    _train_supervised(
        bank, model, train_loader, sampler,
        num_epochs=num_epochs, learning_rate=learning_rate,
        weight_decay=weight_decay, p_mod=p_mod, device=device,
    )

    # Collect calibration logits & labels.
    bank.eval(); model.eval()
    cal_logits_list: List[torch.Tensor] = []
    cal_labels_list: List[torch.Tensor] = []
    test_logits_list: List[torch.Tensor] = []
    test_labels_list: List[torch.Tensor] = []
    with torch.no_grad():
        for batch in cal_loader:
            modalities = {k: v.to(device) for k, v in batch["modalities"].items()}
            presence = batch["presence_mask"].to(device)
            cal_logits_list.append(model(bank(modalities, presence), presence).cpu())
            cal_labels_list.append(batch["label"].cpu())
        for batch in test_loader:
            modalities = {k: v.to(device) for k, v in batch["modalities"].items()}
            presence = batch["presence_mask"].to(device)
            test_logits_list.append(model(bank(modalities, presence), presence).cpu())
            test_labels_list.append(batch["label"].cpu())

    cal_logits = torch.cat(cal_logits_list, dim=0)
    cal_labels = torch.cat(cal_labels_list, dim=0).long()
    test_logits = torch.cat(test_logits_list, dim=0)
    test_labels = torch.cat(test_labels_list, dim=0).long()

    # Temperature scaling (1-D parameter optimised by LBFGS).
    T = nn.Parameter(torch.ones(1))
    optim = torch.optim.LBFGS([T], lr=0.1, max_iter=50)

    def _closure():
        optim.zero_grad()
        loss = F.cross_entropy(cal_logits / T.clamp_min(1e-3), cal_labels)
        loss.backward()
        return loss

    optim.step(_closure)
    T_value = float(T.detach().clamp_min(1e-3).item())

    nll_before = float(F.cross_entropy(test_logits, test_labels).item())
    nll_after = float(F.cross_entropy(test_logits / T_value, test_labels).item())
    acc = float((test_logits.argmax(dim=-1) == test_labels).float().mean().item())

    return {
        "baseline": "mbt_temperature",
        "test_accuracy": acc,
        "test_nll_pre_temp": nll_before,
        "test_nll_post_temp": nll_after,
        "temperature": T_value,
    }


# ---------------------------------------------------------------------------
# Baseline: MBT + marginal split conformal
# ---------------------------------------------------------------------------


def run_mbt_split_cp(
    encoder_bank: nn.Module,
    mbt_factory: Any,
    bank_factory: Any,
    sampler: Any,
    train_loader: Any,
    cal_loader: Any,
    test_loader: Any,
    num_classes: int,
    embedding_dim: int,
    num_epochs: int,
    learning_rate: float,
    weight_decay: float,
    p_mod: float,
    alpha_target: float,
    device: torch.device,
    test_mask_strategy: str = "stratified",
) -> Dict[str, Any]:
    """MBT + softmax + APS marginal split conformal (no Mondrian).

    Designed to exhibit the failure mode that motivates MCCF: full-
    modality coverage hits the target, but partial-modality coverage
    drops because the single global quantile does not adapt to the
    modality-availability shift.

    ``test_mask_strategy`` controls how test-time masks are assigned:
    ``"stratified"`` uses the mask sampler to drop modalities (the
    setup that reveals the failure mode); ``"natural"`` keeps the
    dataset's intrinsic masks. Calibration always uses natural masks
    so the marginal quantile is fitted under the same conditions a
    naive practitioner would use.

    Returns full-modality coverage and partial-modality coverage, plus
    average set sizes.
    """
    bank = bank_factory()
    mbt = mbt_factory()
    model = _MBTSoftmaxHead(mbt, embedding_dim=embedding_dim, num_classes=num_classes)

    _train_supervised(
        bank, model, train_loader, sampler,
        num_epochs=num_epochs, learning_rate=learning_rate,
        weight_decay=weight_decay, p_mod=p_mod, device=device,
    )

    bank.eval(); model.eval()

    # APS score on calibration with natural masks.
    cal_scores_list: List[torch.Tensor] = []
    cal_masks_list: List[torch.Tensor] = []
    with torch.no_grad():
        for batch in cal_loader:
            modalities = {k: v.to(device) for k, v in batch["modalities"].items()}
            presence = batch["presence_mask"].to(device)
            labels = batch["label"].to(device)
            probs = F.softmax(model(bank(modalities, presence), presence), dim=-1)
            p_true = probs.gather(1, labels.long().unsqueeze(-1)).squeeze(-1)
            cal_scores_list.append((1.0 - p_true).cpu())
            cal_masks_list.append(batch["presence_mask"].cpu())
    cal_scores = torch.cat(cal_scores_list, dim=0)
    cal_masks = torch.cat(cal_masks_list, dim=0)

    # Marginal quantile (no Mondrian).
    n = cal_scores.numel()
    k = math.ceil((n + 1) * (1.0 - alpha_target))
    sorted_scores, _ = torch.sort(cal_scores.flatten())
    if k > n:
        q_marginal = float("inf")
    elif k < 1:
        q_marginal = float("-inf")
    else:
        q_marginal = float(sorted_scores[k - 1].item())

    # Test-time evaluation under the chosen mask strategy.
    test_in_set: List[torch.Tensor] = []
    test_set_size: List[torch.Tensor] = []
    test_masks: List[torch.Tensor] = []
    with torch.no_grad():
        for batch in test_loader:
            B = batch["label"].shape[0]
            modalities = {k_: v.to(device) for k_, v in batch["modalities"].items()}
            natural = batch["presence_mask"].to(device)
            if test_mask_strategy == "stratified":
                sampled = sampler.sample(batch_size=B, mode="stratified").to(device)
                presence = natural & sampled
                bad = ~presence.any(dim=1)
                if bad.any():
                    presence[bad] = natural[bad]
            else:
                presence = natural
            labels = batch["label"].to(device)
            probs = F.softmax(model(bank(modalities, presence), presence), dim=-1)
            per_class_scores = 1.0 - probs    # (B, K)
            sets = per_class_scores <= q_marginal
            in_set = sets.gather(1, labels.long().unsqueeze(-1)).squeeze(-1)
            test_in_set.append(in_set.cpu())
            test_set_size.append(sets.sum(dim=-1).cpu())
            test_masks.append(presence.cpu())

    in_set = torch.cat(test_in_set).float()
    set_size = torch.cat(test_set_size).float()
    masks = torch.cat(test_masks, dim=0)

    full_idx = masks.all(dim=-1)
    partial_idx = ~full_idx

    marginal_cov = float(in_set.mean().item())
    marginal_sz = float(set_size.mean().item())
    full_cov = float(in_set[full_idx].mean().item()) if full_idx.any() else float("nan")
    partial_cov = float(in_set[partial_idx].mean().item()) if partial_idx.any() else float("nan")
    full_sz = float(set_size[full_idx].mean().item()) if full_idx.any() else float("nan")
    partial_sz = float(set_size[partial_idx].mean().item()) if partial_idx.any() else float("nan")

    return {
        "baseline": "mbt_split_cp",
        "q_marginal": q_marginal,
        "marginal_coverage": marginal_cov,
        "marginal_avg_set_size": marginal_sz,
        "full_modality_coverage": full_cov,
        "full_modality_avg_set_size": full_sz,
        "partial_modality_coverage": partial_cov,
        "partial_modality_avg_set_size": partial_sz,
        "alpha_target": alpha_target,
    }


# ---------------------------------------------------------------------------
# Baseline: TMC (MCCF architecture without conformal calibration)
# ---------------------------------------------------------------------------


def run_tmc(
    bank: nn.Module,
    mbt: nn.Module,
    evidential_bank: nn.Module,
    combiner: nn.Module,
    test_loader: Any,
    device: torch.device,
) -> Dict[str, Any]:
    """MCCF architecture with Dirichlet MAP prediction (no conformal set).

    This reuses the already-trained MCCF model (bank, mbt, ehb,
    combiner). Spec §8.4 calls for baseline isolation, but for TMC the
    architecture *is* identical to MCCF — the only difference is that
    no conformal calibration is applied. Returns top-1 accuracy.
    """
    bank.eval(); mbt.eval(); evidential_bank.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in test_loader:
            modalities = {k: v.to(device) for k, v in batch["modalities"].items()}
            presence = batch["presence_mask"].to(device)
            labels = batch["label"].to(device)
            embeddings = bank(modalities, presence)
            reprs = mbt(embeddings, presence)
            alphas = evidential_bank(reprs, presence)
            combined = combiner(
                alphas["per_modality_alpha"],
                alphas["global_alpha"],
                presence,
            )
            preds = combined.argmax(dim=-1)
            correct += int((preds == labels).sum().item())
            total += labels.shape[0]
    return {
        "baseline": "tmc",
        "test_accuracy": correct / max(total, 1),
        "n_test": total,
    }


# ---------------------------------------------------------------------------
# Baseline: MCCF without ConfTr penalty
# ---------------------------------------------------------------------------


def run_mccf_no_conftr() -> Dict[str, Any]:
    """Placeholder for the MCCF-without-ConfTr ablation.

    This baseline is realised by the trainer itself: setting
    ``loss.use_conftr_from_epoch`` to a value greater than
    ``training.num_epochs`` produces an MCCF run with ConfTr disabled
    throughout training. Use the standard ``MCCFTrainer`` workflow
    with that config override; no separate function is required. The
    presence of this function in :data:`SUPPORTED_BASELINES` is for
    interface symmetry with the other baselines.
    """
    raise RuntimeError(
        "mccf_no_conftr is not a separate function: re-run the trainer with "
        "loss.use_conftr_from_epoch > training.num_epochs to disable ConfTr "
        "throughout training, and compare against the main MCCF result. "
        "See README and configs/trainer_synthetic.yaml for an example."
    )


# ---------------------------------------------------------------------------
# Deferred baselines
# ---------------------------------------------------------------------------


def run_shaspec_cp(*args, **kwargs) -> Dict[str, Any]:
    raise NotImplementedError(
        "ShaSpec (Wang et al. 2023, 'Multi-modal Learning with Missing "
        "Modality via Shared-Specific Feature Modelling') uses a different "
        "shared/specific feature-extraction architecture. Implementing it "
        "faithfully is beyond the scope of the initial Module 8. The "
        "harness interface accepts this baseline name; supplying an "
        "implementation here will make it work via run_baseline()."
    )


def run_cpmda_nested(*args, **kwargs) -> Dict[str, Any]:
    raise NotImplementedError(
        "CP-MDA-Nested (Zaffran et al. 2023, 'Conformal Prediction with "
        "Missing Values') is a specialised nested-quantile conformal "
        "method for missing data. A faithful implementation is beyond "
        "the scope of the initial Module 8. The harness interface "
        "accepts this baseline name; supplying an implementation here "
        "will make it work via run_baseline()."
    )
