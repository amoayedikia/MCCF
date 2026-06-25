#!/usr/bin/env python
"""Train MCCF from a config file.

Usage::

    PYTHONPATH=. python scripts/train_mccf.py configs/trainer_synthetic.yaml

The script runs the full lifecycle: train -> calibrate -> evaluate ->
optionally run baselines listed in ``evaluation.baselines``. Outputs
(checkpoints, calibrator, evaluation summary) land in
``experiment.output_dir``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Make ``mccf`` importable when this script is run directly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mccf.harness import MCCFTrainer, load_config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Path to a YAML config file.")
    parser.add_argument(
        "--skip-baselines", action="store_true",
        help="Skip baseline comparisons; only train, calibrate, and evaluate MCCF.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    print(f"[train_mccf] Loaded config from {args.config}")
    print(f"[train_mccf] Output dir: {config['experiment']['output_dir']}")
    print(f"[train_mccf] Tracker:    {config['experiment']['tracker']}")

    trainer = MCCFTrainer(config)
    print(f"[train_mccf] Training for {trainer.num_epochs} epochs ...")
    history = trainer.train()
    print(f"[train_mccf] Final train_total={history['train_total'][-1]:.4f}, "
          f"val_acc={history['val_acc'][-1]:.4f}")

    print("[train_mccf] Calibrating ...")
    cal_info = trainer.calibrate()
    print(f"[train_mccf] Fit {len(cal_info['quantiles'])} per-subset quantiles. "
          f"Underpopulated: {len(cal_info['underpopulated'])} subsets.")

    print("[train_mccf] Evaluating on test split ...")
    report = trainer.evaluate(
        split="test",
        mask_strategy=str(config["evaluation"]["test_mask_strategy"]),
    )
    print(f"[train_mccf] Marginal coverage:      {report['marginal_coverage']:.4f}")
    print(f"[train_mccf] Marginal avg set size:  {report['marginal_avg_set_size']:.4f}")
    print(f"[train_mccf] Marginal top-1 accuracy:{report['marginal_accuracy']:.4f}")

    baseline_results = {}
    if not args.skip_baselines:
        for name in config["evaluation"]["baselines"]:
            try:
                print(f"[train_mccf] Running baseline {name} ...")
                baseline_results[name] = trainer.run_baseline(name)
            except NotImplementedError as e:
                print(f"[train_mccf] Skipping baseline {name}: {e}")
            except RuntimeError as e:
                print(f"[train_mccf] Note for baseline {name}: {e}")

    # Persist a JSON summary alongside the checkpoints / calibrator.
    out_dir = Path(config["experiment"]["output_dir"])
    summary_path = out_dir / "summary.json"
    summary = {
        "history": {k: list(map(float, v)) for k, v in history.items()},
        "calibration": {
            "quantiles": {repr(k): float(v) for k, v in cal_info["quantiles"].items()},
            "counts":    {repr(k): int(v)   for k, v in cal_info["counts"].items()},
            "underpopulated":              [repr(k) for k in cal_info["underpopulated"]],
            "insufficient_for_guarantee":  [repr(k) for k in cal_info["insufficient_for_guarantee"]],
        },
        "evaluation": {
            "marginal_coverage":      report["marginal_coverage"],
            "marginal_avg_set_size":  report["marginal_avg_set_size"],
            "marginal_accuracy":      report["marginal_accuracy"],
            "per_subset_coverage":      {repr(k): v for k, v in report["per_subset_coverage"].items()},
            "per_subset_avg_set_size":  {repr(k): v for k, v in report["per_subset_avg_set_size"].items()},
            "per_subset_accuracy":      {repr(k): v for k, v in report["per_subset_accuracy"].items()},
            "per_subset_mean_vacuity":  {repr(k): v for k, v in report["per_subset_mean_vacuity"].items()},
        },
        "baselines": baseline_results,
    }
    with summary_path.open("w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"[train_mccf] Wrote summary to {summary_path}")

    trainer.tracker.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
