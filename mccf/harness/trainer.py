"""MCCFTrainer — the central training and evaluation coordinator.

Wires Modules 1-7 into an executable pipeline per spec §8.

Lifecycle
---------
::

    trainer = MCCFTrainer(config)
    trainer.train()            # full training loop with checkpointing
    trainer.calibrate()        # Mondrian conformal calibration
    report = trainer.evaluate("test", mask_strategy="stratified")
    baseline = trainer.run_baseline("mbt_split_cp")

The trainer maintains an internal ``epoch`` counter, ``best_val_acc``
metric, and ``rng_states`` snapshot to make checkpoint-resume bit-for-
bit reproducible. After :meth:`train`, the latest model is in memory
and on disk at ``output_dir/latest.pt`` (the best-by-validation-
accuracy model is at ``output_dir/best.pt``).
"""

from __future__ import annotations

import copy
import math
import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from mccf.backbone import build_backbone_from_config
from mccf.combiner import DempsterShaferCombiner
from mccf.conformal import MondrianCalibrator, compute_score
from mccf.data import MaskSampler, MultiModalDataset
from mccf.encoders import build_bank_from_config
from mccf.evidential import MultiHeadEvidentialBank
from mccf.loss import TotalLoss

from .baselines import (
    SUPPORTED_BASELINES,
    run_mbt_split_cp,
    run_mbt_temperature,
    run_mccf_no_conftr,
    run_tmc,
    run_cpmda_nested,
    run_shaspec_cp,
)
from .config import validate_config
from .tracker import Tracker, build_tracker


# ---------------------------------------------------------------------------
# Deterministic seeding
# ---------------------------------------------------------------------------


def _seed_everything(seed: int) -> None:
    """Seed all RNGs the trainer touches."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _collate(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Stack tensors per modality, presence, labels."""
    modalities = {
        name: torch.stack([it["modalities"][name] for it in items], dim=0)
        for name in items[0]["modalities"]
    }
    presence_mask = torch.stack([it["presence_mask"] for it in items], dim=0)
    labels = torch.stack([it["label"] for it in items], dim=0)
    return {"modalities": modalities, "presence_mask": presence_mask, "label": labels}


# ---------------------------------------------------------------------------
# MCCFTrainer
# ---------------------------------------------------------------------------


class MCCFTrainer:
    """Training and evaluation coordinator.

    Constructor parameters
    ----------------------
    config : dict
        A validated YAML-loaded config (see ``mccf.harness.config``).
        Pass through :func:`mccf.harness.config.load_config` first to
        ensure required fields are present.

    Notes
    -----
    The trainer instantiates all model components in its ``__init__``.
    Constructing the trainer is therefore not free; for unit tests it
    is reasonable to share a single trainer across closely-related
    assertions.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        validate_config(config)
        self.config = config

        # ---- experiment ----
        self.seed = int(config["experiment"]["seed"])
        self.output_dir = Path(config["experiment"]["output_dir"])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        _seed_everything(self.seed)

        # ---- tracker ----
        self.tracker: Tracker = build_tracker(
            name=str(config["experiment"]["tracker"]),
            log_dir=self.output_dir / "logs",
        )
        self.tracker.log_config(config)

        # ---- device ----
        self.device = torch.device(
            config.get("experiment", {}).get(
                "device",
                "cuda" if torch.cuda.is_available() else "cpu",
            )
        )

        # ---- data ----
        ds_cfg = config["dataset"]
        ds_name = ds_cfg["name"]
        ds_root = ds_cfg["root"]
        ds_config_path = ds_cfg["config_path"]

        self.train_ds_full = MultiModalDataset(
            name=ds_name, split="train", root=ds_root,
            config_path=ds_config_path,
        )
        self.cal_ds = MultiModalDataset(
            name=ds_name, split="calibration", root=ds_root,
            config_path=ds_config_path,
        )
        self.test_ds = MultiModalDataset(
            name=ds_name, split="test", root=ds_root,
            config_path=ds_config_path,
        )
        self.modality_names: Tuple[str, ...] = tuple(self.train_ds_full.modality_names)
        self.num_modalities = self.train_ds_full.num_modalities
        self.num_classes = self.train_ds_full.num_classes

        # ---- internal train/val split ----
        val_frac = float(config["training"]["val_fraction"])
        n_total = len(self.train_ds_full)
        n_val = int(round(n_total * val_frac))
        n_train = n_total - n_val
        rng = np.random.default_rng(self.seed)
        perm = rng.permutation(n_total)
        train_idx = perm[:n_train].tolist()
        val_idx = perm[n_train:].tolist()
        self.train_ds = Subset(self.train_ds_full, train_idx)
        self.val_ds = Subset(self.train_ds_full, val_idx) if n_val > 0 else None

        # Loaders use a seeded generator so shuffle is reproducible.
        self._train_gen = torch.Generator().manual_seed(self.seed)
        batch_size = int(config["training"]["batch_size"])
        self.train_loader = DataLoader(
            self.train_ds, batch_size=batch_size, shuffle=True,
            generator=self._train_gen, collate_fn=_collate,
        )
        self.val_loader = (
            DataLoader(self.val_ds, batch_size=batch_size, shuffle=False, collate_fn=_collate)
            if self.val_ds is not None and len(self.val_ds) > 0 else None
        )
        self.cal_loader = DataLoader(
            self.cal_ds, batch_size=batch_size, shuffle=False, collate_fn=_collate,
        )
        self.test_loader = DataLoader(
            self.test_ds, batch_size=batch_size, shuffle=False, collate_fn=_collate,
        )

        # ---- model ----
        self.bank = build_bank_from_config(
            ds_name, config_path=config["encoders"]["config_path"],
            modality_order=self.train_ds_full.modality_names,
        ).to(self.device)
        self.embedding_dim = self.bank.embedding_dim
        self.mbt = build_backbone_from_config(
            ds_name, config_path=config["mbt"]["config_path"],
        ).to(self.device)
        ev_cfg = config["evidential"]
        self.evidential_bank = MultiHeadEvidentialBank(
            num_modalities=self.num_modalities,
            embedding_dim=self.embedding_dim,
            num_classes=self.num_classes,
            activation=str(ev_cfg.get("activation", "relu")),
            e_max=float(ev_cfg["e_max"]),
        ).to(self.device)
        self.combiner = DempsterShaferCombiner().to(self.device)

        # ---- loss & reconstruction heads (owned by trainer per spec §8.4) ----
        loss_cfg = config["loss"]
        self.use_conftr_from_epoch = int(loss_cfg["use_conftr_from_epoch"])
        self.loss_fn = TotalLoss(
            lambda_kl_max=float(loss_cfg["lambda_kl_max"]),
            lambda_set=float(loss_cfg["lambda_set"]),
            lambda_div=float(loss_cfg["lambda_div"]),
            annealing_length=int(loss_cfg["annealing_length"]),
            alpha_target=float(loss_cfg["alpha_target"]),
            temperature=float(loss_cfg["temperature"]),
            use_conftr=False,    # toggled on at epoch boundary
        )
        self.recon_heads = nn.ModuleList([
            nn.Linear(self.embedding_dim, self.embedding_dim)
            for _ in range(self.num_modalities)
        ]).to(self.device)

        # ---- optimiser & scheduler ----
        params = (
            list(self.bank.parameters())
            + list(self.mbt.parameters())
            + list(self.evidential_bank.parameters())
            + list(self.recon_heads.parameters())
        )
        train_cfg = config["training"]
        opt_name = str(train_cfg["optimiser"]).lower()
        lr = float(train_cfg["learning_rate"])
        wd = float(train_cfg["weight_decay"])
        if opt_name == "adamw":
            self.optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
        elif opt_name == "adam":
            self.optimizer = torch.optim.Adam(params, lr=lr, weight_decay=wd)
        elif opt_name == "sgd":
            self.optimizer = torch.optim.SGD(params, lr=lr, weight_decay=wd, momentum=0.9)
        else:
            raise ValueError(f"Unknown optimiser {opt_name!r}")

        self.num_epochs = int(train_cfg["num_epochs"])
        self.warmup_epochs = int(train_cfg["warmup_epochs"])
        self.gradient_clip_norm = float(train_cfg["gradient_clip_norm"])
        self.scheduler_name = str(train_cfg["scheduler"]).lower()
        self.scheduler = self._build_scheduler()
        self.checkpoint_every_n = int(train_cfg["checkpoint_every_n_epochs"])
        self.p_mod = float(train_cfg["p_mod"])

        # ---- mask sampler ----
        self.mask_sampler = MaskSampler(M=self.num_modalities, p_mod=self.p_mod)

        # ---- calibrator (built lazily; populated by self.calibrate) ----
        cal_cfg = config["calibration"]
        self.calibrator: Optional[MondrianCalibrator] = MondrianCalibrator(
            num_modalities=self.num_modalities,
            num_classes=self.num_classes,
            lambda_u=float(cal_cfg["lambda_u"]),
            alpha_target=float(cal_cfg["alpha_target"]),
            min_subset_size_warn=int(cal_cfg["min_subset_size_warn"]),
            cluster_underpopulated_subsets=bool(
                cal_cfg["cluster_underpopulated_subsets"]
            ),
        )
        self.cal_mask_sampling = str(cal_cfg["mask_sampling_for_calibration"])

        # ---- bookkeeping ----
        self.epoch: int = 0
        self.best_val_acc: float = -1.0
        self._last_train_metrics: Dict[str, float] = {}

    # =========================================================== schedulers
    def _build_scheduler(self):
        steps_per_epoch = max(1, len(self.train_loader))
        total_steps = max(1, self.num_epochs * steps_per_epoch)
        if self.scheduler_name == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=self.num_epochs,
            )
        if self.scheduler_name == "step":
            return torch.optim.lr_scheduler.StepLR(
                self.optimizer, step_size=max(1, self.num_epochs // 3), gamma=0.5,
            )
        if self.scheduler_name in ("constant", "none"):
            return None
        raise ValueError(f"Unknown scheduler {self.scheduler_name!r}")

    def _apply_warmup(self, epoch: int) -> None:
        if self.warmup_epochs <= 0 or epoch >= self.warmup_epochs:
            return
        warm_factor = (epoch + 1) / float(self.warmup_epochs)
        for pg in self.optimizer.param_groups:
            base = pg.get("_base_lr") or pg["lr"]
            pg["_base_lr"] = base
            pg["lr"] = base * warm_factor

    def _restore_post_warmup_lr(self) -> None:
        for pg in self.optimizer.param_groups:
            if "_base_lr" in pg:
                pg["lr"] = pg["_base_lr"]

    # ====================================================== forward helpers
    def _forward_batch(
        self, batch: Dict[str, Any], use_dropout: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]:
        """Run a forward pass and return (embeddings, presence, alphas-dict, combined)."""
        modalities = {k: v.to(self.device) for k, v in batch["modalities"].items()}
        presence_natural = batch["presence_mask"].to(self.device)
        if use_dropout:
            dropout = self.mask_sampler.sample(
                batch_size=presence_natural.shape[0], mode="bernoulli",
            ).to(self.device)
            presence = presence_natural & dropout
            bad = ~presence.any(dim=1)
            if bad.any():
                presence[bad] = presence_natural[bad]
        else:
            presence = presence_natural
        embeddings = self.bank(modalities, presence)
        reprs = self.mbt(embeddings, presence)
        alphas = self.evidential_bank(reprs, presence)
        combined = self.combiner(
            alphas["per_modality_alpha"], alphas["global_alpha"], presence,
        )
        return embeddings, presence, {**alphas, "_reprs": reprs}, combined

    # ============================================================ training
    def train(self) -> Dict[str, List[float]]:
        """Full training loop.

        Returns a history dict with per-epoch train/val metrics. Side
        effects: writes checkpoints to ``output_dir``, logs metrics via
        the configured tracker, updates ``self.best_val_acc``.
        """
        history: Dict[str, List[float]] = {
            "train_total": [], "train_edl": [], "train_kl": [],
            "train_set": [], "train_div": [],
            "val_acc": [], "val_loss": [],
            "lr": [], "lambda_kl": [],
        }
        # On a fresh run (self.epoch == 0), re-seed RNGs so that two
        # trainers built independently from the same config produce the
        # same training trajectory regardless of any global-RNG drift
        # that happened between construction and train() (spec §8.4 —
        # Reproducibility). On a resumed run, the loaded checkpoint
        # already restored RNG state, so we skip this re-seed.
        if self.epoch == 0:
            _seed_everything(self.seed)
            self._train_gen.manual_seed(self.seed)
        start_epoch = self.epoch
        for epoch in range(start_epoch, self.num_epochs):
            # Toggle ConfTr at the configured boundary.
            self.loss_fn.use_conftr = epoch >= self.use_conftr_from_epoch
            self._apply_warmup(epoch)

            self.bank.train(); self.mbt.train()
            self.evidential_bank.train(); self.recon_heads.train()

            epoch_total = epoch_edl = epoch_kl = epoch_set = epoch_div = 0.0
            n_batches = 0
            for batch in self.train_loader:
                embeddings, presence, alphas, combined = self._forward_batch(
                    batch, use_dropout=True,
                )
                if self.loss_fn.use_conftr:
                    per_class_scores = compute_score(
                        combined, "all",
                        lambda_u=float(self.config["calibration"]["lambda_u"]),
                        num_classes=self.num_classes,
                    )
                else:
                    per_class_scores = None

                bottleneck = alphas["_reprs"]["global"]
                loss_out = self.loss_fn({
                    "combined_alpha":          combined,
                    "per_modality_alpha":      alphas["per_modality_alpha"],
                    "scores":                  per_class_scores,
                    "labels":                  batch["label"].to(self.device),
                    "bottleneck_repr":         bottleneck,
                    "per_modality_embeddings": embeddings,
                    "presence_mask":           presence,
                    "reconstruction_heads":    self.recon_heads,
                    "epoch":                   epoch,
                })
                self.optimizer.zero_grad(set_to_none=True)
                loss_out["total"].backward()
                if self.gradient_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self._all_params(), self.gradient_clip_norm,
                    )
                self.optimizer.step()
                epoch_total += float(loss_out["total"].item())
                epoch_edl += float(loss_out["edl"].item())
                epoch_kl += float(loss_out["kl"].item())
                epoch_set += float(loss_out["set"].item())
                epoch_div += float(loss_out["div"].item())
                n_batches += 1

            if self.warmup_epochs > 0 and epoch + 1 == self.warmup_epochs:
                self._restore_post_warmup_lr()
            if self.scheduler is not None:
                self.scheduler.step()

            avg_total = epoch_total / max(n_batches, 1)
            history["train_total"].append(avg_total)
            history["train_edl"].append(epoch_edl / max(n_batches, 1))
            history["train_kl"].append(epoch_kl / max(n_batches, 1))
            history["train_set"].append(epoch_set / max(n_batches, 1))
            history["train_div"].append(epoch_div / max(n_batches, 1))
            history["lambda_kl"].append(float(self.loss_fn.kl_schedule(epoch)))
            history["lr"].append(self.optimizer.param_groups[0]["lr"])

            val_acc, val_loss = self._validate()
            history["val_acc"].append(val_acc)
            history["val_loss"].append(val_loss)

            self._last_train_metrics = {
                "train/total": avg_total,
                "train/edl":   history["train_edl"][-1],
                "train/kl":    history["train_kl"][-1],
                "train/set":   history["train_set"][-1],
                "train/div":   history["train_div"][-1],
                "train/lr":    history["lr"][-1],
                "train/lambda_kl": history["lambda_kl"][-1],
                "train/use_conftr": float(self.loss_fn.use_conftr),
                "val/acc":     val_acc,
                "val/loss":    val_loss,
            }
            self.tracker.log_metrics(self._last_train_metrics, step=epoch)

            # Best-by-val checkpoint.
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.save_checkpoint(self.output_dir / "best.pt")
            # Periodic checkpoint.
            if self.checkpoint_every_n > 0 and (epoch + 1) % self.checkpoint_every_n == 0:
                self.save_checkpoint(self.output_dir / f"epoch_{epoch + 1}.pt")

            # self.epoch tracks the number of completed epochs (not the
            # current loop index). After completing iteration `epoch`,
            # we have completed `epoch + 1` epochs.
            self.epoch = epoch + 1

        self.save_checkpoint(self.output_dir / "latest.pt")
        return history

    def _validate(self) -> Tuple[float, float]:
        """Run validation: returns (accuracy, mean EDL loss)."""
        if self.val_loader is None:
            return float("nan"), float("nan")
        self.bank.eval(); self.mbt.eval(); self.evidential_bank.eval()
        correct = 0
        total = 0
        loss_sum = 0.0
        with torch.no_grad():
            for batch in self.val_loader:
                _, _, alphas, combined = self._forward_batch(batch, use_dropout=False)
                labels = batch["label"].to(self.device)
                preds = combined.argmax(dim=-1)
                correct += int((preds == labels).sum().item())
                total += labels.shape[0]
                # EDL component only (lightweight).
                from mccf.loss import edl_loss
                loss_sum += float(edl_loss(combined, labels, num_classes=self.num_classes).item()) * labels.shape[0]
        return correct / max(total, 1), loss_sum / max(total, 1)

    # ============================================================= helpers
    def _all_params(self):
        for m in (self.bank, self.mbt, self.evidential_bank, self.recon_heads):
            yield from m.parameters()

    # ============================================================ calibrate
    def calibrate(self) -> Dict[str, Any]:
        """Run Mondrian conformal calibration on the calibration split.

        Iterates over the calibration loader once (with the configured
        mask sampling strategy), collects scores and masks, calls
        :meth:`MondrianCalibrator.fit`, and writes the fitted state to
        ``output_dir/calibrator.pt``.
        """
        self.bank.eval(); self.mbt.eval(); self.evidential_bank.eval()
        all_scores: List[torch.Tensor] = []
        all_masks: List[torch.Tensor] = []

        # The mask sampler is freshly seeded so that calibration is
        # bit-for-bit reproducible across runs with the same config.
        cal_sampler = MaskSampler(M=self.num_modalities, p_mod=self.p_mod)
        with torch.no_grad():
            for batch in self.cal_loader:
                B = batch["label"].shape[0]
                modalities = {k: v.to(self.device) for k, v in batch["modalities"].items()}
                natural = batch["presence_mask"].to(self.device)
                if self.cal_mask_sampling == "stratified":
                    sampled = cal_sampler.sample(batch_size=B, mode="stratified").to(self.device)
                    presence = natural & sampled
                    bad = ~presence.any(dim=1)
                    if bad.any():
                        presence[bad] = natural[bad]
                elif self.cal_mask_sampling == "bernoulli":
                    sampled = cal_sampler.sample(batch_size=B, mode="bernoulli").to(self.device)
                    presence = natural & sampled
                    bad = ~presence.any(dim=1)
                    if bad.any():
                        presence[bad] = natural[bad]
                else:
                    presence = natural

                embeddings = self.bank(modalities, presence)
                reprs = self.mbt(embeddings, presence)
                alphas = self.evidential_bank(reprs, presence)
                combined = self.combiner(
                    alphas["per_modality_alpha"], alphas["global_alpha"], presence,
                )
                labels = batch["label"].to(self.device)
                scores = compute_score(
                    combined, labels,
                    lambda_u=float(self.config["calibration"]["lambda_u"]),
                    num_classes=self.num_classes,
                )
                all_scores.append(scores.cpu())
                all_masks.append(presence.cpu())

        cal_scores = torch.cat(all_scores, dim=0)
        cal_masks = torch.cat(all_masks, dim=0)
        import warnings as _w
        with _w.catch_warnings():
            _w.simplefilter("default")  # keep warnings on for spec compliance
            info = self.calibrator.fit(cal_scores, cal_masks)
        self.calibrator.save(self.output_dir / "calibrator.pt")
        self.tracker.log_summary({"calibration": info})
        return info

    # ============================================================ evaluate
    def evaluate(
        self,
        split: str = "test",
        mask_strategy: str = "stratified",
    ) -> Dict[str, Any]:
        """Run evaluation on the chosen split.

        Returns the Mondrian coverage report plus per-subset top-1
        accuracy and (if labels are available) per-modality vacuity
        statistics.
        """
        if self.calibrator is None or not self.calibrator.fitted:
            raise RuntimeError(
                "MCCFTrainer.evaluate: calibrator has not been fit. "
                "Call trainer.calibrate() first."
            )
        if split == "test":
            loader = self.test_loader
        elif split == "calibration":
            loader = self.cal_loader
        else:
            raise ValueError(f"Unknown split {split!r}: expected 'test' or 'calibration'.")

        if mask_strategy not in {"stratified", "natural", "all_present"}:
            raise ValueError(
                f"Unknown mask_strategy {mask_strategy!r}: expected "
                f"'stratified', 'natural', or 'all_present'."
            )

        self.bank.eval(); self.mbt.eval(); self.evidential_bank.eval()
        all_per_class_scores: List[torch.Tensor] = []
        all_masks: List[torch.Tensor] = []
        all_labels: List[torch.Tensor] = []
        all_preds: List[torch.Tensor] = []
        all_vacuity: List[torch.Tensor] = []  # per-sample vacuity for diagnostics

        eval_sampler = MaskSampler(M=self.num_modalities, p_mod=self.p_mod)

        with torch.no_grad():
            for batch in loader:
                B = batch["label"].shape[0]
                modalities = {k: v.to(self.device) for k, v in batch["modalities"].items()}
                natural = batch["presence_mask"].to(self.device)
                if mask_strategy == "stratified":
                    sampled = eval_sampler.sample(batch_size=B, mode="stratified").to(self.device)
                    presence = natural & sampled
                    bad = ~presence.any(dim=1)
                    if bad.any():
                        presence[bad] = natural[bad]
                elif mask_strategy == "natural":
                    presence = natural
                else:  # all_present
                    presence = torch.ones_like(natural, dtype=torch.bool)
                    presence = presence & natural  # respect dataset's intrinsic absences

                embeddings = self.bank(modalities, presence)
                reprs = self.mbt(embeddings, presence)
                alphas = self.evidential_bank(reprs, presence)
                combined = self.combiner(
                    alphas["per_modality_alpha"], alphas["global_alpha"], presence,
                )
                per_class_scores = compute_score(
                    combined, "all",
                    lambda_u=float(self.config["calibration"]["lambda_u"]),
                    num_classes=self.num_classes,
                )
                preds = combined.argmax(dim=-1)
                S = combined.sum(dim=-1)
                vacuity = self.num_classes / S    # (B,)

                all_per_class_scores.append(per_class_scores.cpu())
                all_masks.append(presence.cpu())
                all_labels.append(batch["label"].cpu())
                all_preds.append(preds.cpu())
                all_vacuity.append(vacuity.cpu())

        per_class_scores_t = torch.cat(all_per_class_scores, dim=0)
        masks_t = torch.cat(all_masks, dim=0)
        labels_t = torch.cat(all_labels, dim=0)
        preds_t = torch.cat(all_preds, dim=0)
        vacuity_t = torch.cat(all_vacuity, dim=0)

        # Mondrian coverage report.
        report = self.calibrator.coverage_report(per_class_scores_t, masks_t, labels_t)

        # Per-subset top-1 accuracy and mean vacuity.
        per_subset_acc: Dict[Tuple, float] = {}
        per_subset_vacuity: Dict[Tuple, float] = {}
        for n in range(masks_t.shape[0]):
            key = tuple(bool(x.item()) for x in masks_t[n])
            per_subset_acc.setdefault(key, []).append(int(preds_t[n].item() == labels_t[n].item()))
            per_subset_vacuity.setdefault(key, []).append(float(vacuity_t[n].item()))
        per_subset_acc = {k: float(np.mean(v)) for k, v in per_subset_acc.items()}
        per_subset_vacuity = {k: float(np.mean(v)) for k, v in per_subset_vacuity.items()}

        marginal_acc = float((preds_t == labels_t).float().mean().item())

        result = {
            **report,
            "per_subset_accuracy": per_subset_acc,
            "per_subset_mean_vacuity": per_subset_vacuity,
            "marginal_accuracy": marginal_acc,
            "split": split,
            "mask_strategy": mask_strategy,
        }
        self.tracker.log_summary({"evaluation": result})
        return result

    # ========================================================= run_baseline
    def run_baseline(self, baseline_name: str) -> Dict[str, Any]:
        """Run one of the supported baselines (spec §8.2).

        See ``mccf.harness.baselines`` for the list of supported names
        and which are implemented in this initial harness.
        """
        if baseline_name not in SUPPORTED_BASELINES:
            raise ValueError(
                f"Unknown baseline {baseline_name!r}: expected one of "
                f"{sorted(SUPPORTED_BASELINES)}"
            )

        # Independent factories so each baseline gets a fresh model
        # (spec §8.4 — Baseline isolation).
        ds_name = self.config["dataset"]["name"]
        bank_factory: Callable = lambda: build_bank_from_config(
            ds_name, config_path=self.config["encoders"]["config_path"],
            modality_order=self.modality_names,
        ).to(self.device)
        mbt_factory: Callable = lambda: build_backbone_from_config(
            ds_name, config_path=self.config["mbt"]["config_path"],
        ).to(self.device)

        train_cfg = self.config["training"]
        common_kwargs = dict(
            encoder_bank=self.bank,
            mbt_factory=mbt_factory,
            bank_factory=bank_factory,
            sampler=self.mask_sampler,
            train_loader=self.train_loader,
            cal_loader=self.cal_loader,
            test_loader=self.test_loader,
            num_classes=self.num_classes,
            embedding_dim=self.embedding_dim,
            num_epochs=int(train_cfg["num_epochs"]),
            learning_rate=float(train_cfg["learning_rate"]),
            weight_decay=float(train_cfg["weight_decay"]),
            p_mod=float(train_cfg["p_mod"]),
            device=self.device,
        )

        if baseline_name == "mbt_temperature":
            result = run_mbt_temperature(**common_kwargs)
        elif baseline_name == "mbt_split_cp":
            result = run_mbt_split_cp(
                **common_kwargs,
                alpha_target=float(self.config["calibration"]["alpha_target"]),
                test_mask_strategy=str(self.config["evaluation"]["test_mask_strategy"]),
            )
        elif baseline_name == "tmc":
            result = run_tmc(
                bank=self.bank, mbt=self.mbt,
                evidential_bank=self.evidential_bank, combiner=self.combiner,
                test_loader=self.test_loader, device=self.device,
            )
        elif baseline_name == "mccf_no_conftr":
            result = run_mccf_no_conftr()
        elif baseline_name == "shaspec_cp":
            result = run_shaspec_cp(**common_kwargs)
        elif baseline_name == "cpmda_nested":
            result = run_cpmda_nested(**common_kwargs)
        else:
            raise AssertionError(f"unreachable: {baseline_name}")

        self.tracker.log_summary({f"baseline/{baseline_name}": result})
        return result

    # =========================================================== checkpoints
    def save_checkpoint(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "epoch": int(self.epoch),
            "best_val_acc": float(self.best_val_acc),
            "config": self.config,
            "bank":            self.bank.state_dict(),
            "mbt":             self.mbt.state_dict(),
            "evidential_bank": self.evidential_bank.state_dict(),
            "recon_heads":     self.recon_heads.state_dict(),
            "optimizer":       self.optimizer.state_dict(),
            "scheduler":       (self.scheduler.state_dict() if self.scheduler is not None else None),
            # RNG states for bit-for-bit resumption.
            "rng": {
                "torch":  torch.get_rng_state(),
                "cuda":   torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "numpy":  np.random.get_state(),
                "python": random.getstate(),
                "loader_generator": self._train_gen.get_state(),
            },
        }
        torch.save(payload, str(path))

    def load_checkpoint(self, path: Path) -> None:
        path = Path(path)
        payload = torch.load(str(path), map_location=self.device, weights_only=False)
        if payload.get("schema_version") != 1:
            raise ValueError(
                f"Unsupported checkpoint schema_version: {payload.get('schema_version')}"
            )
        self.bank.load_state_dict(payload["bank"])
        self.mbt.load_state_dict(payload["mbt"])
        self.evidential_bank.load_state_dict(payload["evidential_bank"])
        self.recon_heads.load_state_dict(payload["recon_heads"])
        self.optimizer.load_state_dict(payload["optimizer"])
        if self.scheduler is not None and payload["scheduler"] is not None:
            self.scheduler.load_state_dict(payload["scheduler"])
        self.epoch = int(payload["epoch"])
        self.best_val_acc = float(payload["best_val_acc"])
        # Restore RNG states for bit-for-bit resumption.
        rng = payload["rng"]
        torch.set_rng_state(rng["torch"])
        if rng.get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng["cuda"])
        np.random.set_state(rng["numpy"])
        random.setstate(rng["python"])
        self._train_gen.set_state(rng["loader_generator"])
