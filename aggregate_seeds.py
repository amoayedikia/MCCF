#!/usr/bin/env python3
"""
aggregate_seeds.py
==================

Aggregate MCCF + baseline metrics across seed runs for any dataset.

This is the argparse-based, dataset-agnostic replacement for the original
synthetic-only version. Run-seed-sweep wrappers (avmnist / cmu_mosei / ...)
call it with:

    python aggregate_seeds.py \
        --results-dir results \
        --pattern "mccf_<dataset>_seed_*" \
        --out results/aggregate_<dataset>.json

It discovers all subdirectories of <results-dir> matching <pattern>,
loads summary.json from each, and aggregates metrics across seeds.

----------------------------------------------------------------------
WHAT CHANGED IN THIS VERSION (Split-CP NaN fix)
----------------------------------------------------------------------
The MBT+Split-CP baseline does NOT emit a per-subset coverage dict -- it
applies a single global quantile and the harness only buckets test points
into "full modality" vs "partial modality". The previous aggregator tried
to read a non-existent ``per_subset_coverage`` field for Split-CP, found
nothing, and wrote ``NaN`` for ``per_subset_coverage_spread``.

This version instead aggregates the fields Split-CP actually emits
(``full_modality_coverage`` / ``partial_modality_coverage`` and the
corresponding set sizes) and computes the FULL-vs-PARTIAL coverage gap --
which is exactly the RQ2 diagnostic reported in the paper's comparison
table. For an apples-to-apples comparison it also computes the same
full-vs-partial gap for MCCF from MCCF's per-subset coverage (full =
all-modalities-present subset, partial = mean over every subset with at
least one absent modality). Empty metrics now serialise as ``null``
instead of invalid-JSON ``NaN``.

Expected summary.json structure (per seed, matches harness output):
    {
      "evaluation": {
        "marginal_coverage": float,
        "marginal_avg_set_size": float,
        "marginal_accuracy": float,
        "per_subset_coverage": {<subset_key>: float, ...},
        "per_subset_avg_set_size": {<subset_key>: float, ...},          # optional
        "per_subset_mean_vacuity": {<subset_key>: float, ...},          # optional
        "per_subset_accuracy":     {<subset_key>: float, ...},          # optional
      },
      "baselines": {
        "mbt_temperature":  {"test_accuracy": float,
                             "test_nll_post_temp": float},               # optional
        "mbt_split_cp":     {"marginal_coverage": float,
                             "marginal_avg_set_size": float,
                             "full_modality_coverage": float,
                             "partial_modality_coverage": float,
                             "full_modality_avg_set_size": float,
                             "partial_modality_avg_set_size": float},
        "tmc":              {"test_accuracy": float}                     # optional
      },
      "seed": int
    }

Missing fields are handled gracefully -- the script reports whatever
each summary contains and notes any baselines that were skipped.
"""

import argparse
import glob
import json
import pathlib
import statistics
import sys
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def mean_std(xs: List[float]) -> Tuple[Optional[float], Optional[float]]:
    if len(xs) == 0:
        return (None, None)
    if len(xs) < 2:
        return (statistics.mean(xs), 0.0)
    return (statistics.mean(xs), statistics.stdev(xs))


def safe_get(d: dict, *keys, default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def collect_metric(summaries: List[dict], *keys) -> List[float]:
    """Pull a single scalar metric from each summary, dropping any missing
    or non-finite (NaN) values."""
    vals = []
    for s in summaries:
        v = safe_get(s, *keys)
        if v is None:
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if fv != fv:          # drop NaN
            continue
        vals.append(fv)
    return vals


def collect_per_subset(summaries: List[dict], *keys) -> Dict[str, List[float]]:
    """Pull a per-subset dict from each summary; return subset -> [values across seeds]."""
    out: Dict[str, List[float]] = {}
    for s in summaries:
        d = safe_get(s, *keys)
        if not isinstance(d, dict):
            continue
        for sub, v in d.items():
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if fv != fv:
                continue
            out.setdefault(sub, []).append(fv)
    return out


def is_full_subset_key(key: str) -> bool:
    """A subset key like '(True, True, True)' is the full-modality subset iff
    it contains at least one 'True' and zero 'False'."""
    return ("False" not in key) and ("True" in key)


def mccf_full_minus_partial_gap(summary: dict) -> Optional[float]:
    """For one seed, compute |cov_full - mean(cov_partial)| from MCCF's
    per-subset coverage, mirroring the Split-CP full-vs-partial diagnostic."""
    per_sub = safe_get(summary, "evaluation", "per_subset_coverage")
    if not isinstance(per_sub, dict) or len(per_sub) < 2:
        return None
    full_vals = [float(v) for k, v in per_sub.items() if is_full_subset_key(k)]
    partial_vals = [float(v) for k, v in per_sub.items() if not is_full_subset_key(k)]
    if not full_vals or not partial_vals:
        return None
    full_cov = statistics.mean(full_vals)
    partial_cov = statistics.mean(partial_vals)
    return abs(full_cov - partial_cov)


def cp_full_minus_partial_gap(summary: dict) -> Optional[float]:
    """For one seed, compute |full_modality_coverage - partial_modality_coverage|
    from the Split-CP baseline's emitted bucket coverages."""
    full = safe_get(summary, "baselines", "mbt_split_cp", "full_modality_coverage")
    partial = safe_get(summary, "baselines", "mbt_split_cp", "partial_modality_coverage")
    if full is None or partial is None:
        return None
    try:
        full, partial = float(full), float(partial)
    except (TypeError, ValueError):
        return None
    if full != full or partial != partial:
        return None
    return abs(full - partial)


def fmt_table_row(name: str, vals: List[float]) -> str:
    m, sd = mean_std(vals)
    n = len(vals)
    if m is None:
        return f"{name:<44} {'n/a':>10}     {'':<10}   (n=0)"
    return f"{name:<44} {m:>10.4f}  ±  {sd:<10.4f}   (n={n})"


# ---------------------------------------------------------------------------
# Main aggregation
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True, type=pathlib.Path,
                    help="Parent directory containing per-seed result subdirs.")
    ap.add_argument("--pattern", required=True,
                    help="Glob pattern matching per-seed subdir names "
                         "(e.g. 'mccf_avmnist_seed_*').")
    ap.add_argument("--out", required=True, type=pathlib.Path,
                    help="Path to write the aggregate JSON.")
    args = ap.parse_args()

    results_dir = args.results_dir.expanduser().resolve()
    if not results_dir.is_dir():
        print(f"[aggregate] ERROR: results-dir {results_dir} does not exist", file=sys.stderr)
        return 2

    seed_dirs = sorted(glob.glob(str(results_dir / args.pattern)))
    if not seed_dirs:
        print(f"[aggregate] ERROR: no directories match "
              f"{results_dir / args.pattern}", file=sys.stderr)
        return 2

    summaries = []
    skipped = []
    for d in seed_dirs:
        p = pathlib.Path(d) / "summary.json"
        if not p.exists():
            skipped.append((d, "no summary.json"))
            continue
        try:
            summaries.append(json.loads(p.read_text()))
        except json.JSONDecodeError as e:
            skipped.append((d, f"invalid JSON: {e}"))

    print(f"[aggregate] discovered {len(seed_dirs)} candidate dirs, "
          f"loaded {len(summaries)} summaries")
    for d, why in skipped:
        print(f"  - skipped {pathlib.Path(d).name}: {why}")
    if not summaries:
        print("[aggregate] no valid summaries; nothing to aggregate.", file=sys.stderr)
        return 2

    # ------------------------------------------------------------------
    # MCCF marginal metrics
    # ------------------------------------------------------------------
    mccf_cov = collect_metric(summaries, "evaluation", "marginal_coverage")
    mccf_sz  = collect_metric(summaries, "evaluation", "marginal_avg_set_size")
    mccf_acc = collect_metric(summaries, "evaluation", "marginal_accuracy")

    # ------------------------------------------------------------------
    # Per-subset MCCF coverage -> subset -> values across seeds
    # ------------------------------------------------------------------
    mccf_per_sub_cov = collect_per_subset(summaries, "evaluation", "per_subset_coverage")
    mccf_per_sub_sz  = collect_per_subset(summaries, "evaluation", "per_subset_avg_set_size")
    mccf_per_sub_vac = collect_per_subset(summaries, "evaluation", "per_subset_mean_vacuity")
    mccf_per_sub_acc = collect_per_subset(summaries, "evaluation", "per_subset_accuracy")

    # Per-seed subset spread = max(coverage_subset) - min(coverage_subset).
    mccf_subset_spread = []
    for s in summaries:
        per_sub = safe_get(s, "evaluation", "per_subset_coverage")
        if isinstance(per_sub, dict) and len(per_sub) >= 2:
            vals = [float(v) for v in per_sub.values()]
            mccf_subset_spread.append(max(vals) - min(vals))

    # MCCF full-vs-partial gap (apples-to-apples with Split-CP).
    mccf_fp_gap = [g for g in (mccf_full_minus_partial_gap(s) for s in summaries)
                   if g is not None]
    # MCCF full / partial coverage buckets, aggregated for the table.
    mccf_full_cov, mccf_partial_cov = [], []
    for s in summaries:
        per_sub = safe_get(s, "evaluation", "per_subset_coverage")
        if not isinstance(per_sub, dict) or len(per_sub) < 2:
            continue
        fulls = [float(v) for k, v in per_sub.items() if is_full_subset_key(k)]
        parts = [float(v) for k, v in per_sub.items() if not is_full_subset_key(k)]
        if fulls:
            mccf_full_cov.append(statistics.mean(fulls))
        if parts:
            mccf_partial_cov.append(statistics.mean(parts))

    # ------------------------------------------------------------------
    # Baselines: Split-CP
    # ------------------------------------------------------------------
    cp_cov   = collect_metric(summaries, "baselines", "mbt_split_cp", "marginal_coverage")
    cp_sz    = collect_metric(summaries, "baselines", "mbt_split_cp", "marginal_avg_set_size")
    cp_full_cov    = collect_metric(summaries, "baselines", "mbt_split_cp", "full_modality_coverage")
    cp_partial_cov = collect_metric(summaries, "baselines", "mbt_split_cp", "partial_modality_coverage")
    cp_full_sz     = collect_metric(summaries, "baselines", "mbt_split_cp", "full_modality_avg_set_size")
    cp_partial_sz  = collect_metric(summaries, "baselines", "mbt_split_cp", "partial_modality_avg_set_size")
    cp_fp_gap = [g for g in (cp_full_minus_partial_gap(s) for s in summaries)
                 if g is not None]

    # Legacy: true per-subset coverage for Split-CP (absent by construction;
    # kept so downstream consumers do not KeyError, but reported as empty).
    cp_per_sub_cov = collect_per_subset(summaries,
                                        "baselines", "mbt_split_cp", "per_subset_coverage")

    temp_acc = collect_metric(summaries, "baselines", "mbt_temperature", "test_accuracy")
    temp_nll = collect_metric(summaries, "baselines", "mbt_temperature", "test_nll_post_temp")
    tmc_acc  = collect_metric(summaries, "baselines", "tmc", "test_accuracy")

    # ------------------------------------------------------------------
    # Console table
    # ------------------------------------------------------------------
    print(f"\n{'Metric':<44} {'Mean':>10}     {'Std':<10}     n")
    print("-" * 82)
    print(fmt_table_row("MCCF marginal coverage",          mccf_cov))
    print(fmt_table_row("MCCF marginal set size",          mccf_sz))
    print(fmt_table_row("MCCF marginal accuracy",          mccf_acc))
    print(fmt_table_row("MCCF full-modality coverage",     mccf_full_cov))
    print(fmt_table_row("MCCF partial-modality coverage",  mccf_partial_cov))
    print(fmt_table_row("MCCF full-vs-partial gap",        mccf_fp_gap))
    print(fmt_table_row("MCCF per-subset coverage spread", mccf_subset_spread))
    print("-" * 82)
    print(fmt_table_row("Split-CP marginal coverage",      cp_cov))
    print(fmt_table_row("Split-CP marginal set size",      cp_sz))
    print(fmt_table_row("Split-CP full-modality coverage", cp_full_cov))
    print(fmt_table_row("Split-CP partial-modality coverage", cp_partial_cov))
    print(fmt_table_row("Split-CP full-vs-partial gap",    cp_fp_gap))
    print("-" * 82)
    print(fmt_table_row("MBT+Temperature test accuracy",   temp_acc))
    print(fmt_table_row("MBT+Temperature post-T NLL",      temp_nll))
    print(fmt_table_row("TMC test accuracy",               tmc_acc))

    # ------------------------------------------------------------------
    # Per-subset breakdown
    # ------------------------------------------------------------------
    if mccf_per_sub_cov:
        print("\nPer-subset MCCF coverage (target depends on alpha):")
        for sub in sorted(mccf_per_sub_cov.keys()):
            vals = mccf_per_sub_cov[sub]
            m, sd = mean_std(vals)
            print(f"  {sub:<32}  mean={m:.4f}  std={sd:.4f}  "
                  f"min={min(vals):.4f}  max={max(vals):.4f}  (n={len(vals)})")

    if mccf_per_sub_acc:
        print("\nPer-subset MCCF top-1 accuracy:")
        for sub in sorted(mccf_per_sub_acc.keys()):
            vals = mccf_per_sub_acc[sub]
            m, sd = mean_std(vals)
            print(f"  {sub:<32}  mean={m:.4f}  std={sd:.4f}  "
                  f"min={min(vals):.4f}  max={max(vals):.4f}  (n={len(vals)})")

    # ------------------------------------------------------------------
    # Persist aggregate JSON
    # ------------------------------------------------------------------
    def block(values: List[float]) -> dict:
        m, sd = mean_std(values)
        return {"mean": m, "std": sd, "values": values}

    def persubset_block(d: Dict[str, List[float]]) -> dict:
        return {sub: block(vals) for sub, vals in sorted(d.items())}

    out = {
        "pattern": args.pattern,
        "results_dir": str(results_dir),
        "n_seeds_discovered": len(seed_dirs),
        "n_seeds_loaded": len(summaries),
        "skipped": [{"dir": d, "reason": r} for d, r in skipped],
        "mccf": {
            "marginal_coverage":          block(mccf_cov),
            "marginal_avg_set_size":      block(mccf_sz),
            "marginal_accuracy":          block(mccf_acc),
            "full_modality_coverage":     block(mccf_full_cov),
            "partial_modality_coverage":  block(mccf_partial_cov),
            "full_minus_partial_gap":     block(mccf_fp_gap),
            "per_subset_coverage_spread": block(mccf_subset_spread),
            "per_subset_coverage":        persubset_block(mccf_per_sub_cov),
            "per_subset_avg_set_size":    persubset_block(mccf_per_sub_sz),
            "per_subset_mean_vacuity":    persubset_block(mccf_per_sub_vac),
            "per_subset_accuracy":        persubset_block(mccf_per_sub_acc),
        },
        "mbt_split_cp": {
            "marginal_coverage":          block(cp_cov),
            "marginal_avg_set_size":      block(cp_sz),
            "full_modality_coverage":     block(cp_full_cov),
            "partial_modality_coverage":  block(cp_partial_cov),
            "full_modality_avg_set_size": block(cp_full_sz),
            "partial_modality_avg_set_size": block(cp_partial_sz),
            "full_minus_partial_gap":     block(cp_fp_gap),
            # Retained for backward compatibility; empty unless a future
            # harness emits a true per-subset coverage dict for Split-CP.
            "per_subset_coverage":        persubset_block(cp_per_sub_cov),
        },
        "mbt_temperature": {
            "test_accuracy":              block(temp_acc),
            "test_nll_post_temp":         block(temp_nll),
        },
        "tmc": {
            "test_accuracy":              block(tmc_acc),
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    # allow_nan=False guarantees standards-compliant JSON; empty metrics are
    # already None, so this will not raise.
    args.out.write_text(json.dumps(out, indent=2, allow_nan=False))
    print(f"\n[aggregate] wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
