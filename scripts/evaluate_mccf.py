#!/usr/bin/env python
"""Evaluate a trained MCCF model from a checkpoint.

Usage::

    PYTHONPATH=. python scripts/evaluate_mccf.py \\
        configs/trainer_synthetic.yaml \\
        --checkpoint results/mccf_synthetic/best.pt \\
        --split test --mask-strategy stratified

Assumes that ``trainer.calibrate()`` has already produced a calibrator
file under ``experiment.output_dir/calibrator.pt`` (which happens
automatically when the training script is run end-to-end).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mccf.conformal import MondrianCalibrator
from mccf.harness import MCCFTrainer, load_config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Path to the same YAML config used for training.")
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Path to a checkpoint produced by training.")
    parser.add_argument("--calibrator", type=Path, default=None,
                        help="Optional explicit path to a fitted calibrator file. "
                             "Defaults to <output_dir>/calibrator.pt.")
    parser.add_argument("--split", choices=["test", "calibration"], default="test")
    parser.add_argument("--mask-strategy",
                        choices=["stratified", "natural", "all_present"],
                        default="stratified")
    args = parser.parse_args()

    config = load_config(args.config)
    trainer = MCCFTrainer(config)
    trainer.load_checkpoint(args.checkpoint)
    print(f"[evaluate_mccf] Loaded checkpoint epoch={trainer.epoch}, "
          f"best_val_acc={trainer.best_val_acc:.4f}")

    cal_path = args.calibrator or (Path(config["experiment"]["output_dir"]) / "calibrator.pt")
    if not cal_path.exists():
        raise FileNotFoundError(
            f"Calibrator file {cal_path} does not exist. Run training (or "
            f"trainer.calibrate()) first."
        )
    trainer.calibrator.load(cal_path)
    print(f"[evaluate_mccf] Loaded calibrator from {cal_path} "
          f"({len(trainer.calibrator.quantiles)} per-subset quantiles)")

    report = trainer.evaluate(split=args.split, mask_strategy=args.mask_strategy)
    print(f"[evaluate_mccf] Marginal coverage:      {report['marginal_coverage']:.4f}")
    print(f"[evaluate_mccf] Marginal avg set size:  {report['marginal_avg_set_size']:.4f}")
    print(f"[evaluate_mccf] Marginal top-1 accuracy:{report['marginal_accuracy']:.4f}")
    print(f"[evaluate_mccf] Per-subset coverage:")
    for k, v in report["per_subset_coverage"].items():
        sz = report["per_subset_avg_set_size"][k]
        acc = report["per_subset_accuracy"].get(k, float("nan"))
        n = report["per_subset_count"].get(k, 0)
        print(f"    {k}: cov={v:.3f}, set_size={sz:.2f}, acc={acc:.3f}, n={n}")

    trainer.tracker.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
