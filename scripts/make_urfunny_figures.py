"""
Generate the three TPAMI-style UR-FUNNY figures from per-seed summary.json
files, matching the style established for AVMNIST and CMU-MOSEI in the
previous sessions (serif 9pt, navy/crimson palette, vector PDF, no
top/right spines).

Inputs (one per seed, layout from train_mccf.py):
    <results-dir>/mccf_urfunny_seed_<N>/summary.json

Outputs (in --out-dir):
    fig_urfunny_per_subset_coverage.pdf
    fig_urfunny_training_curve.pdf
    fig_urfunny_vacuity_vs_accuracy.pdf

Usage:
    python scripts/make_urfunny_figures.py \\
        --results-dir ~/Downloads/urfunny_results \\
        --out-dir     ~/Documents/MCCF/paper/figures

The three figures are produced jointly because they share font and
palette setup; running them as separate scripts would duplicate that
boilerplate. The layout exactly mirrors the MOSEI versions to keep the
paper's visual rhythm consistent across benchmarks.

Notes
-----
* per_subset_coverage / per_subset_avg_set_size / per_subset_mean_vacuity
  are aggregated across seeds inside this script using per-seed summary
  JSONs; we do NOT rely on aggregate_urfunny.json because that file does
  not record per-seed values for set-size or vacuity.
* per_subset_accuracy is also pulled from per-seed JSONs. The
  aggregate_seeds.py fix from this session adds aggregated values to
  aggregate_urfunny.json too, but pulling from per-seed lets this script
  be used standalone without requiring a recent aggregator run.
* MBT+SplitCP per-subset coverage is pulled from each per-seed summary's
  baselines.mbt_split_cp.per_subset_coverage block.
"""

import argparse
import glob
import json
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Tuple

# Headless backend in case this runs on a server without a display.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ----- shared TPAMI style ---------------------------------------------------

NAVY    = "#1f3a5f"
CRIMSON = "#a51c30"
TEAL    = "#2a7d8c"   # used for 2-modality markers (matches MOSEI fig 4)

plt.rcParams.update({
    "font.family":      "serif",
    "font.serif":       ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size":        9,
    "axes.labelsize":   9,
    "axes.titlesize":   9,
    "legend.fontsize":  8,
    "xtick.labelsize":  8,
    "ytick.labelsize":  8,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "grid.linestyle":    "-",
    "grid.color":        "#d0d0d0",
    "savefig.bbox":      "tight",
    "savefig.pad_inches": 0.02,
    "pdf.fonttype":      42,    # TrueType embedded for camera-ready
})


def _mean_std(xs: List[float]) -> Tuple[float, float]:
    if not xs:
        return float("nan"), float("nan")
    if len(xs) == 1:
        return xs[0], 0.0
    return statistics.mean(xs), statistics.stdev(xs)


# ----- summary loading ------------------------------------------------------

def load_summaries(results_dir: Path, pattern: str) -> List[dict]:
    paths = sorted(glob.glob(str(results_dir / pattern / "summary.json")))
    if not paths:
        raise FileNotFoundError(
            f"No per-seed summaries match {results_dir/pattern/'summary.json'}"
        )
    out = []
    for p in paths:
        out.append(json.loads(Path(p).read_text()))
        print(f"[figures]   loaded {p}")
    return out


def collect_per_subset(summaries, *keys) -> Dict[str, List[float]]:
    out: Dict[str, List[float]] = {}
    for s in summaries:
        cur = s
        for k in keys:
            if not isinstance(cur, dict) or k not in cur:
                cur = None
                break
            cur = cur[k]
        if isinstance(cur, dict):
            for sub, v in cur.items():
                out.setdefault(sub, []).append(float(v))
    return out


# ----- subset-key ordering --------------------------------------------------

def _modality_count(key: str) -> int:
    """Count present modalities in a subset key.

    Accepts keys like '(T,A,V,M)', '(T,T,F,F)', '(text,audio)', '1110', etc.
    Tries a few common encodings.
    """
    s = key.strip()
    # binary string '1100'
    if len(s) > 0 and set(s) <= {"0", "1"}:
        return s.count("1")
    # tuple of T/F or bullet/circle
    if "T" in s or "F" in s:
        return s.count("T")
    if "\u2022" in s or "\u25CB" in s:
        return s.count("\u2022")
    # comma-separated modality names -- count tokens
    inner = s.strip("()[]{}")
    parts = [p.strip() for p in inner.split(",") if p.strip()]
    return len(parts)


def order_subsets(keys: List[str]) -> List[str]:
    """Sort subsets by (modality count desc, key asc) to match paper convention."""
    return sorted(keys, key=lambda k: (-_modality_count(k), k))


# ----- figure 1: per-subset coverage bar chart ------------------------------

def fig_per_subset_coverage(summaries: List[dict], out_path: Path,
                            alpha_target: float = 0.10) -> None:
    mccf = collect_per_subset(summaries, "evaluation", "per_subset_coverage")
    cp   = collect_per_subset(summaries, "baselines", "mbt_split_cp",
                              "per_subset_coverage")

    if not mccf:
        raise ValueError("No MCCF per_subset_coverage in any summary.")
    subset_order = order_subsets(list(mccf.keys()))
    target = 1.0 - alpha_target

    mccf_means = [_mean_std(mccf[s])[0] for s in subset_order]
    mccf_stds  = [_mean_std(mccf[s])[1] for s in subset_order]
    if cp:
        cp_means = [_mean_std(cp.get(s, []))[0] for s in subset_order]
        cp_stds  = [_mean_std(cp.get(s, []))[1] for s in subset_order]
    else:
        cp_means = cp_stds = None

    n = len(subset_order)
    x = np.arange(n)
    w = 0.36

    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    ax.bar(x - (w/2 if cp_means is not None else 0), mccf_means, w,
           yerr=mccf_stds, color=NAVY, label="MCCF",
           ecolor="black", capsize=2)
    if cp_means is not None:
        ax.bar(x + w/2, cp_means, w, yerr=cp_stds, color=CRIMSON,
               label="MBT + Split-CP", ecolor="black", capsize=2)

    ax.axhline(target, color="grey", linestyle="--", linewidth=1.0,
               label=f"Target $1-\\alpha = {target:.2f}$")
    ax.set_xticks(x)
    ax.set_xticklabels(subset_order, rotation=45, ha="right")
    ax.set_xlabel("Modality-presence subset")
    ax.set_ylabel("Empirical coverage")
    ax.set_ylim(min(0.5, target - 0.4), 1.0)
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[figures] wrote {out_path}")


# ----- figure 2: training curve ---------------------------------------------

def _extract_val_curve(s: dict) -> List[float]:
    """Pull val accuracy per epoch from a summary. Tries a few keys."""
    for keys in (("training", "val_accuracy"),
                 ("training", "validation_accuracy"),
                 ("history", "val_accuracy"),
                 ("history", "validation_accuracy")):
        cur = s
        ok = True
        for k in keys:
            if isinstance(cur, dict) and k in cur:
                cur = cur[k]
            else:
                ok = False
                break
        if ok and isinstance(cur, list) and len(cur) > 0:
            return [float(v) for v in cur]
    return []


def fig_training_curve(summaries: List[dict], out_path: Path,
                       warmup_epochs: int = 5,
                       kl_max_epoch: int = 30,
                       lambda_kl_max: float = 0.025) -> None:
    curves = [_extract_val_curve(s) for s in summaries]
    curves = [c for c in curves if c]
    if not curves:
        print(f"[figures] WARNING: no val curves found in summaries; "
              f"skipping {out_path.name}. Make sure summary.json includes "
              f"training.val_accuracy.")
        return

    T = min(len(c) for c in curves)
    arr = np.array([c[:T] for c in curves], dtype=np.float32)
    epochs = np.arange(1, T + 1)
    mean = arr.mean(axis=0)
    std  = arr.std(axis=0)

    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.fill_between(epochs, mean - std, mean + std,
                    color=NAVY, alpha=0.18, label=r"$\pm 1$ std (5 seeds)")
    ax.plot(epochs, mean, color=NAVY, linewidth=1.5, label="mean")

    # shaded warm-up region
    ax.axvspan(0, warmup_epochs, color="#cccccc", alpha=0.35, linewidth=0)
    ax.text(warmup_epochs / 2.0, ax.get_ylim()[1] * 0.98, "warm-up",
            ha="center", va="top", fontsize=7, color="#444444")
    # dotted line at KL anneal max
    if kl_max_epoch <= T:
        ax.axvline(kl_max_epoch, color="#444444", linestyle=":", linewidth=1.0)
        ax.text(kl_max_epoch, ax.get_ylim()[0] + 0.005,
                f"$\\lambda_{{KL,\\max}} = {lambda_kl_max}$",
                ha="center", va="bottom", fontsize=7, color="#444444")

    ax.set_xlabel("Training epoch")
    ax.set_ylabel("Validation accuracy")
    ax.set_xlim(1, T)
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[figures] wrote {out_path}  (final {mean[-1]:.4f} +- {std[-1]:.4f})")


# ----- figure 3: vacuity-vs-accuracy scatter --------------------------------

def fig_vacuity_vs_accuracy(summaries: List[dict], out_path: Path) -> None:
    vac = collect_per_subset(summaries, "evaluation", "per_subset_mean_vacuity")
    acc = collect_per_subset(summaries, "evaluation", "per_subset_accuracy")
    if not vac or not acc:
        raise ValueError(
            "Both per_subset_mean_vacuity and per_subset_accuracy must be "
            "present in summary.json -> evaluation."
        )

    shared = sorted(set(vac.keys()) & set(acc.keys()))
    if not shared:
        raise ValueError("No subset keys shared between vacuity and accuracy maps.")

    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    seen_labels = set()
    for s in shared:
        m = _modality_count(s)
        if   m == 4: color, marker, lbl = NAVY,    "o", "4 modalities"
        elif m == 3: color, marker, lbl = NAVY,    "s", "3 modalities"
        elif m == 2: color, marker, lbl = TEAL,    "D", "2 modalities"
        elif m == 1: color, marker, lbl = CRIMSON, "^", "1 modality"
        else:        color, marker, lbl = "#777", "x", f"{m} modalities"
        v_mean, _      = _mean_std(vac[s])
        a_mean, a_std  = _mean_std(acc[s])
        label = lbl if lbl not in seen_labels else None
        seen_labels.add(lbl)
        ax.errorbar(v_mean, a_mean, yerr=a_std, fmt=marker, color=color,
                    markersize=5, linewidth=0, elinewidth=0.8, capsize=2,
                    label=label)
        # annotate with subset key
        ax.annotate(s, (v_mean, a_mean),
                    textcoords="offset points", xytext=(5, 3),
                    fontsize=6.5, color="#444")

    ax.set_xlabel(r"Per-subset mean vacuity $\bar{u}$")
    ax.set_ylabel("Per-subset top-1 accuracy")
    ax.legend(loc="best", frameon=False)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[figures] wrote {out_path}")


# ----- main -----------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--results-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--pattern", default="mccf_urfunny_seed_*",
                    help="Glob for per-seed result dirs.")
    ap.add_argument("--alpha-target", type=float, default=0.10)
    ap.add_argument("--warmup-epochs", type=int, default=5)
    ap.add_argument("--kl-max-epoch", type=int, default=30)
    ap.add_argument("--lambda-kl-max", type=float, default=0.05)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summaries = load_summaries(args.results_dir, args.pattern)

    fig_per_subset_coverage(
        summaries,
        args.out_dir / "fig_urfunny_per_subset_coverage.pdf",
        alpha_target=args.alpha_target,
    )
    fig_training_curve(
        summaries,
        args.out_dir / "fig_urfunny_training_curve.pdf",
        warmup_epochs=args.warmup_epochs,
        kl_max_epoch=args.kl_max_epoch,
        lambda_kl_max=args.lambda_kl_max,
    )
    fig_vacuity_vs_accuracy(
        summaries,
        args.out_dir / "fig_urfunny_vacuity_vs_accuracy.pdf",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
