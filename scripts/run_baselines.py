#!/usr/bin/env python
"""Run baseline comparison methods.

Usage::

    PYTHONPATH=. python scripts/run_baselines.py \\
        configs/trainer_synthetic.yaml \\
        --baselines mbt_temperature mbt_split_cp tmc

If ``--baselines`` is omitted, the list from
``evaluation.baselines`` in the config is used.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mccf.harness import MCCFTrainer, load_config
from mccf.harness.baselines import SUPPORTED_BASELINES


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument(
        "--baselines", nargs="+", default=None,
        help=f"Baselines to run. Available: {sorted(SUPPORTED_BASELINES)}",
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=None,
        help="Optional MCCF checkpoint to load before running TMC-style "
             "architecture-sharing baselines.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    trainer = MCCFTrainer(config)
    if args.checkpoint is not None:
        trainer.load_checkpoint(args.checkpoint)
        print(f"[run_baselines] Loaded MCCF checkpoint from {args.checkpoint}")

    baselines = args.baselines or list(config["evaluation"]["baselines"])
    results = {}
    for name in baselines:
        if name not in SUPPORTED_BASELINES:
            print(f"[run_baselines] Unknown baseline {name!r}; skipping.")
            continue
        try:
            print(f"[run_baselines] Running {name} ...")
            results[name] = trainer.run_baseline(name)
            print(f"[run_baselines] {name} done.")
        except NotImplementedError as e:
            print(f"[run_baselines] {name}: not implemented — {e}")
        except RuntimeError as e:
            print(f"[run_baselines] {name}: {e}")

    out = Path(config["experiment"]["output_dir"]) / "baselines.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"[run_baselines] Wrote {out}")
    trainer.tracker.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
