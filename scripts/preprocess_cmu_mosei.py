"""
Preprocess CMU-MOSEI raw features into the .npy layout that
``mccf.data.loaders`` expects.

Source format: the MultiBench pickle (``mosei_senti_data.pkl``,
``mosei_raw.pkl``, or the affect-processed variants), which contains a
top-level dict with ``train``/``valid``/``test`` keys. Each split is a
dict with at least:

    {
        'vision': ndarray (N, 50, 35),
        'audio':  ndarray (N, 50, 74),
        'text':   ndarray (N, 50, 300),
        'labels': ndarray (N, 1) or (N,) of continuous sentiment in [-3, 3],
        ...
    }

Some MultiBench variants use 'image' instead of 'vision' or 'language'
instead of 'text'; this script tries both.

The 7-class target follows the standard MOSEI sentiment discretisation:

    class_id = clip(round(score), -3, 3) + 3   in {0, 1, ..., 6}

so 0 = highly negative, 3 = neutral, 6 = highly positive.

Usage:
    python scripts/preprocess_cmu_mosei.py \
        --raw-pickle ~/data/cmu_mosei/raw/mosei_senti_data.pkl \
        --out-dir    ~/data/cmu_mosei/preprocessed \
        [--cal-size 2000] [--seed 42]

Output layout (matches configs/datasets.yaml -> cmu_mosei):

    out-dir/
    ├── text.npy             (N_total, 50, 300)  float32
    ├── audio.npy            (N_total, 50, 74)   float32
    ├── visual.npy           (N_total, 50, 35)   float32
    ├── labels.npy           (N_total,)          int64    (7-class, 0..6)
    ├── presence.npy         (N_total, 3)        bool     (all-True; ModDrop at train time)
    ├── manifest.json
    └── splits/
        ├── train_indices.npy        int64
        ├── calibration_indices.npy  int64
        └── test_indices.npy         int64

Convention (same as AVMNIST):
  * train pool = MOSEI train + valid  (the trainer carves its own val from this
    pool via training.val_fraction at run time)
  * calibration is carved STRATIFIED on the 7-class label from the train pool
  * test is MOSEI test verbatim, placed at the tail of the master arrays
"""

import argparse
import json
import pickle
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

_MODALITY_KEY_ALIASES = {
    "text":   ["text", "language", "linguistic"],
    "audio":  ["audio", "acoustic"],
    "visual": ["vision", "visual", "video"],
}


def _resolve_modality(split: dict, canonical: str) -> np.ndarray:
    """Find one of the known aliases for a modality in a split dict."""
    for key in _MODALITY_KEY_ALIASES[canonical]:
        if key in split:
            return np.asarray(split[key])
    raise KeyError(
        f"None of {_MODALITY_KEY_ALIASES[canonical]} found in split. "
        f"Available keys: {sorted(split.keys())}"
    )


def _resolve_labels(split: dict) -> np.ndarray:
    for key in ["labels", "label", "y", "sentiment"]:
        if key in split:
            arr = np.asarray(split[key])
            return arr.squeeze() if arr.ndim > 1 else arr
    raise KeyError(
        f"No label-like key in split. Available: {sorted(split.keys())}"
    )


def load_mosei_pickle(pkl_path: Path) -> Dict[str, dict]:
    """Load the MultiBench MOSEI pickle and return a dict with train/valid/test."""
    print(f"[preprocess] loading {pkl_path}")
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    if not isinstance(data, dict):
        raise TypeError(f"Expected dict at top level of pickle, got {type(data)}")

    # MultiBench has used both 'valid' and 'val' historically.
    split_key_map = {}
    for canonical, aliases in [("train", ["train"]),
                               ("valid", ["valid", "val", "validation"]),
                               ("test",  ["test"])]:
        for a in aliases:
            if a in data:
                split_key_map[canonical] = a
                break
        if canonical not in split_key_map:
            raise KeyError(
                f"No '{canonical}' split found in pickle. Top-level keys: "
                f"{sorted(data.keys())}"
            )

    return {c: data[k] for c, k in split_key_map.items()}


# ---------------------------------------------------------------------------
# Shape / dtype coercion
# ---------------------------------------------------------------------------

EXPECTED_SHAPES = {
    "text":   (50, 300),   # GloVe-300 over T=50
    "audio":  (50,  74),   # COVAREP
    "visual": (50,  35),   # Facet
}


def coerce_sequence(arr: np.ndarray, name: str) -> np.ndarray:
    """Coerce a modality array to (N, T, F) float32 and validate against expected shape."""
    arr = np.asarray(arr)

    # MultiBench has shipped some MOSEI variants as (N, F, T); transpose if so.
    expected_t, expected_f = EXPECTED_SHAPES[name]
    if arr.ndim != 3:
        raise ValueError(
            f"{name}: expected 3D (N, T, F), got shape {arr.shape}"
        )
    n, dim1, dim2 = arr.shape
    if (dim1, dim2) == (expected_t, expected_f):
        pass  # already (N, T, F)
    elif (dim1, dim2) == (expected_f, expected_t):
        print(f"[preprocess]   {name}: transposing (N, F, T) -> (N, T, F)")
        arr = arr.transpose(0, 2, 1)
    else:
        raise ValueError(
            f"{name}: unexpected (T, F) = ({dim1}, {dim2}); "
            f"expected {(expected_t, expected_f)} or its transpose"
        )

    arr = arr.astype(np.float32, copy=False)

    # NaN / Inf cleaning. MOSEI audio + visual have these in the wild.
    bad = ~np.isfinite(arr)
    n_bad = int(bad.sum())
    if n_bad > 0:
        pct = 100.0 * n_bad / arr.size
        print(f"[preprocess]   {name}: replacing {n_bad} non-finite values "
              f"({pct:.4f}%) with 0.0")
        arr[bad] = 0.0

    return arr


def labels_continuous_to_7class(scores: np.ndarray) -> np.ndarray:
    """Standard MOSEI 7-class discretisation: round to int, clip [-3, 3], shift by +3."""
    s = np.asarray(scores).astype(np.float32).reshape(-1)
    # Replace NaN labels with 0 (neutral) -- extremely rare but worth handling
    nan_mask = ~np.isfinite(s)
    if int(nan_mask.sum()) > 0:
        print(f"[preprocess]   labels: {int(nan_mask.sum())} non-finite -> neutral (3)")
        s[nan_mask] = 0.0
    cls = np.clip(np.round(s).astype(np.int64), -3, 3) + 3
    return cls.astype(np.int64)


# ---------------------------------------------------------------------------
# Per-feature z-score (fit on train pool, apply to all)
# ---------------------------------------------------------------------------

def fit_feature_zscore(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-feature mean/std over the (N, T) axes -> shape (F,)."""
    mu = arr.mean(axis=(0, 1)).astype(np.float32)
    sd = arr.std(axis=(0, 1)).astype(np.float32)
    sd = np.where(sd < 1e-6, np.float32(1.0), sd)
    return mu, sd


def apply_feature_zscore(arr: np.ndarray,
                          mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    # Broadcast over (N, T): mu/sd are (F,)
    return ((arr - mu[None, None, :]) / sd[None, None, :]).astype(np.float32)


# ---------------------------------------------------------------------------
# Stratified train/cal split
# ---------------------------------------------------------------------------

def stratified_train_cal_split(labels: np.ndarray, cal_size: int,
                               n_classes: int, seed: int
                               ) -> Tuple[np.ndarray, np.ndarray]:
    """Stratified carve of `cal_size` indices from the train pool, the rest is train.

    Handles class imbalance gracefully: if any class has fewer samples than
    its proportional cal allocation, we cap at floor(class_count / 2) for that
    class and redistribute the deficit to over-supplied classes.
    """
    rng = np.random.default_rng(seed)
    N = labels.shape[0]
    class_counts = np.bincount(labels, minlength=n_classes)
    print(f"[preprocess]   train-pool class hist: {class_counts.tolist()}")
    if any(c == 0 for c in class_counts):
        empty = [k for k, c in enumerate(class_counts) if c == 0]
        raise ValueError(f"Empty classes in train pool: {empty}; cannot stratify.")

    # Proportional target per class
    targets = (class_counts.astype(np.float64) * (cal_size / N)).astype(np.int64)
    targets = np.maximum(targets, 1)  # at least one per class
    # Cap so we never starve a class
    caps = class_counts // 2
    over = np.maximum(targets - caps, 0).sum()
    targets = np.minimum(targets, caps)
    # Redistribute the over-shoot to classes with headroom
    if over > 0:
        headroom = caps - targets
        order = np.argsort(-headroom)
        i = 0
        while over > 0 and i < n_classes:
            k = order[i]
            give = min(over, headroom[k])
            targets[k] += give
            over -= give
            i += 1
        if over > 0:
            print(f"[preprocess]   WARNING: could not place {over} cal samples; "
                  f"cal will be {targets.sum()} (asked for {cal_size})")
    print(f"[preprocess]   cal allocation per class: {targets.tolist()}  "
          f"(total {int(targets.sum())})")

    cal_idx, tr_idx = [], []
    for k in range(n_classes):
        ck = np.where(labels == k)[0]
        rng.shuffle(ck)
        cal_idx.extend(ck[: targets[k]])
        tr_idx.extend(ck[targets[k] :])

    return (np.array(sorted(tr_idx), dtype=np.int64),
            np.array(sorted(cal_idx), dtype=np.int64))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--raw-pickle", required=True, type=Path,
                    help="Path to the MultiBench MOSEI pickle.")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--cal-size", type=int, default=2000,
                    help="Total stratified calibration size carved from "
                         "(train + valid). Default 2000 gives ~285 per "
                         "subset across 7 modality subsets, well above the "
                         "min-50 warning threshold.")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    pkl  = args.raw_pickle.expanduser().resolve()
    out  = args.out_dir.expanduser().resolve()
    (out / "splits").mkdir(parents=True, exist_ok=True)

    print(f"[preprocess] raw_pickle = {pkl}")
    print(f"[preprocess] out_dir    = {out}")

    data = load_mosei_pickle(pkl)
    K = 7
    N_total = sum(_resolve_labels(s).shape[0] for s in data.values())
    print(f"[preprocess] split sizes:")
    for c in ("train", "valid", "test"):
        print(f"  {c:>6}: {_resolve_labels(data[c]).shape[0]}")
    print(f"[preprocess] N_total = {N_total}")

    # ------------------------------------------------------------------
    # Coerce modalities + labels per split
    # ------------------------------------------------------------------
    print("[preprocess] shape coercion + NaN cleaning...")
    coerced = {}  # coerced[split][modality] = (N_s, T, F) float32
    label_arrays = {}
    for c in ("train", "valid", "test"):
        coerced[c] = {}
        for m in ("text", "audio", "visual"):
            coerced[c][m] = coerce_sequence(_resolve_modality(data[c], m), m)
        label_arrays[c] = labels_continuous_to_7class(_resolve_labels(data[c]))
        for m in ("text", "audio", "visual"):
            assert coerced[c][m].shape[0] == label_arrays[c].shape[0], \
                f"{c}/{m}: N mismatch with labels"

    # ------------------------------------------------------------------
    # Build train pool = train + valid (in that order). Test stays separate.
    # ------------------------------------------------------------------
    print("[preprocess] building train pool = train + valid...")
    train_pool = {
        m: np.concatenate([coerced["train"][m], coerced["valid"][m]], axis=0)
        for m in ("text", "audio", "visual")
    }
    train_pool_labels = np.concatenate(
        [label_arrays["train"], label_arrays["valid"]], axis=0
    )
    n_train_pool = train_pool_labels.shape[0]
    n_test = label_arrays["test"].shape[0]
    print(f"[preprocess] train_pool N = {n_train_pool}, test N = {n_test}")

    # ------------------------------------------------------------------
    # Per-feature z-score: fit on train pool, apply to train pool + test.
    # ------------------------------------------------------------------
    print("[preprocess] per-feature z-score (fit on train pool)...")
    norm_stats = {}
    for m in ("text", "audio", "visual"):
        mu, sd = fit_feature_zscore(train_pool[m])
        train_pool[m] = apply_feature_zscore(train_pool[m], mu, sd)
        coerced["test"][m] = apply_feature_zscore(coerced["test"][m], mu, sd)
        norm_stats[m] = {"mean_first10": mu[:10].tolist(),
                         "std_first10":  sd[:10].tolist(),
                         "n_features": int(mu.shape[0])}
        print(f"  {m:<6}: F={mu.shape[0]}  "
              f"mu[range]=[{mu.min():.3f}, {mu.max():.3f}]  "
              f"sd[range]=[{sd.min():.3f}, {sd.max():.3f}]")

    # ------------------------------------------------------------------
    # Concatenate master arrays: train_pool first, then test.
    # ------------------------------------------------------------------
    print("[preprocess] writing master arrays...")
    text_all   = np.concatenate([train_pool["text"],   coerced["test"]["text"]],   axis=0)
    audio_all  = np.concatenate([train_pool["audio"],  coerced["test"]["audio"]],  axis=0)
    visual_all = np.concatenate([train_pool["visual"], coerced["test"]["visual"]], axis=0)
    labels_all = np.concatenate([train_pool_labels, label_arrays["test"]], axis=0)
    N_master   = labels_all.shape[0]
    assert N_master == n_train_pool + n_test
    presence_all = np.ones((N_master, 3), dtype=bool)

    print(f"  text.npy     shape={text_all.shape}     dtype={text_all.dtype}")
    print(f"  audio.npy    shape={audio_all.shape}    dtype={audio_all.dtype}")
    print(f"  visual.npy   shape={visual_all.shape}   dtype={visual_all.dtype}")
    print(f"  labels.npy   shape={labels_all.shape}   dtype={labels_all.dtype}")
    print(f"  presence.npy shape={presence_all.shape} dtype={presence_all.dtype}")

    np.save(out / "text.npy",     text_all)
    np.save(out / "audio.npy",    audio_all)
    np.save(out / "visual.npy",   visual_all)
    np.save(out / "labels.npy",   labels_all)
    np.save(out / "presence.npy", presence_all)

    # ------------------------------------------------------------------
    # Stratified train/cal split of the train pool. Test = trailing block.
    # ------------------------------------------------------------------
    print(f"[preprocess] stratified train/cal split "
          f"(cal_size={args.cal_size}, seed={args.seed})...")
    tr_idx, cal_idx = stratified_train_cal_split(
        train_pool_labels, args.cal_size, n_classes=K, seed=args.seed,
    )
    test_idx = np.arange(n_train_pool, N_master, dtype=np.int64)
    assert set(tr_idx).isdisjoint(set(cal_idx)), "train/cal not disjoint"

    np.save(out / "splits" / "train_indices.npy",       tr_idx)
    np.save(out / "splits" / "calibration_indices.npy", cal_idx)
    np.save(out / "splits" / "test_indices.npy",        test_idx)

    # Verify per-subset cal headroom (for Mondrian quantile stability).
    cal_per_class = np.bincount(labels_all[cal_idx], minlength=K)
    # With 3 modalities -> 7 non-empty subsets; cal will be evenly assigned
    # across subsets at test time, so per-subset count = cal_total / 7.
    per_subset = len(cal_idx) // 7
    print(f"  train_indices       N={len(tr_idx)}    class_hist="
          f"{np.bincount(labels_all[tr_idx], minlength=K).tolist()}")
    print(f"  calibration_indices N={len(cal_idx)}  class_hist={cal_per_class.tolist()}")
    print(f"    -> per-subset cal at test time: ~{per_subset}  "
          f"(warn threshold = 50)")
    print(f"  test_indices        N={len(test_idx)}  class_hist="
          f"{np.bincount(labels_all[test_idx], minlength=K).tolist()}")

    if per_subset < 50:
        print(f"  WARNING: per-subset cal {per_subset} < 50 warn threshold")

    # ------------------------------------------------------------------
    # Manifest
    # ------------------------------------------------------------------
    manifest = {
        "dataset": "cmu_mosei",
        "modality_names": ["text", "audio", "visual"],
        "modality_shapes": {
            "text":   list(EXPECTED_SHAPES["text"]),
            "audio":  list(EXPECTED_SHAPES["audio"]),
            "visual": list(EXPECTED_SHAPES["visual"]),
        },
        "num_modalities": 3,
        "num_classes": K,
        "label_scheme": "MOSEI 7-class Likert: clip(round(score), -3, 3) + 3",
        "N_total": int(N_master),
        "splits": {
            "train":       int(len(tr_idx)),
            "calibration": int(len(cal_idx)),
            "test":        int(len(test_idx)),
        },
        "seed": args.seed,
        "normalisation": {
            "scheme": "per-feature z-score, fit on train+valid pool",
            "stats_first10": norm_stats,
        },
        "source": {
            "pickle": str(pkl),
            "split_construction": "train + valid -> train pool; test verbatim",
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[preprocess] wrote {out / 'manifest.json'}")
    print("[preprocess] done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
