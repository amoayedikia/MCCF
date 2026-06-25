"""
Preprocess UR-FUNNY (humor) raw features into the .npy layout that
``mccf.data.loaders`` expects.

Source format: the MultiBench "humor" pickle (also distributed under the
filename ``humor.pkl`` or via ``datasets/affect/get_data.py`` in the
MultiBench repo). The pickle contains a top-level dict with
``train``/``valid``/``test`` keys; each split is a dict with at least:

    {
        'text':   ndarray (N, T, 300),     # GloVe-300 over T timesteps
        'audio':  ndarray (N, T,  81),     # COVAREP-81
        'vision': ndarray (N, T,  371),    # OpenFace2-371
        'labels': ndarray (N,) ints in {0, 1} OR (N, 1) OR (N, 2) one-hot,
        ...
    }

Common aliases handled: ``language`` for text, ``acoustic`` for audio,
``visual`` / ``video`` for vision, ``y`` / ``label`` for labels.

Common label encodings handled:
  * 1D ints in {0, 1}                  -- used as-is
  * 1D float in [0, 1]                 -- thresholded at 0.5
  * 2D (N, 2) one-hot                  -- argmax
  * 2D (N, 1) ints/floats              -- squeezed then handled above

Sequence-length compatibility:
  Some MultiBench builds use T=20, others T=50.  The default config
  (configs/datasets.yaml -> urfunny -> modality_shapes) assumes T=50.
  If your pickle uses a different T, pass ``--target-seq-len`` and we'll
  pad (zeros) or truncate (drop trailing frames) to match, AND update
  configs/datasets.yaml + configs/encoders.yaml accordingly before
  training.

Usage:
    python scripts/preprocess_urfunny.py \\
        --raw-pickle ~/data/urfunny/raw/humor.pkl \\
        --out-dir    ~/data/urfunny/preprocessed \\
        [--cal-size 1800] [--seed 42] [--target-seq-len 50]

Output layout (matches configs/datasets.yaml -> urfunny):

    out-dir/
    ├── text.npy             (N_total, 20, 300)  float32
    ├── audio.npy            (N_total, 20, 81)   float32
    ├── visual.npy           (N_total, 20, 371)  float32
    ├── labels.npy           (N_total,)          int64    (binary, 0..1)
    ├── presence.npy         (N_total, 3)        bool     (all-True; ModDrop at train time)
    ├── manifest.json
    └── splits/
        ├── train_indices.npy        int64
        ├── calibration_indices.npy  int64
        └── test_indices.npy         int64

Convention (same as MOSEI):
  * train pool = UR-FUNNY train + valid  (the trainer carves its own val
    from this pool via training.val_fraction at run time)
  * calibration is carved STRATIFIED on the binary label from the train pool
  * test is UR-FUNNY test verbatim, placed at the tail of the master arrays

Calibration sizing:
  With M=3 there are 2^M - 1 = 7 non-empty modality-presence subsets at
  test time (same as MOSEI).  Default cal_size = 1800 gives ~257 per
  subset, well above the min-50 warn threshold.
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
    "text":   ["text", "language", "linguistic", "glove"],
    "audio":  ["audio", "acoustic", "covarep"],
    "visual": ["vision", "visual", "video", "openface"],
}


def _resolve_modality(split: dict, canonical: str) -> np.ndarray:
    for key in _MODALITY_KEY_ALIASES[canonical]:
        if key in split:
            return np.asarray(split[key])
    raise KeyError(
        f"None of {_MODALITY_KEY_ALIASES[canonical]} found in split. "
        f"Available keys: {sorted(split.keys())}"
    )


def _resolve_labels(split: dict) -> np.ndarray:
    for key in ["labels", "label", "y", "humor"]:
        if key in split:
            return np.asarray(split[key])
    raise KeyError(
        f"No label-like key in split. Available: {sorted(split.keys())}"
    )


def load_urfunny_pickle(pkl_path: Path) -> Dict[str, dict]:
    print(f"[preprocess] loading {pkl_path}")
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)
    if not isinstance(data, dict):
        raise TypeError(f"Expected dict at top level of pickle, got {type(data)}")

    split_key_map = {}
    for canonical, aliases in [("train", ["train"]),
                               ("valid", ["valid", "val", "validation", "dev"]),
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

EXPECTED_FEATURE_DIMS = {
    "text":   300,   # GloVe-300
    "audio":   81,   # COVAREP (UR-FUNNY uses 81; MOSEI uses 74)
    "visual":  371,  # OpenFace2 (UR-FUNNY MultiBench build uses 371; MOSEI uses 35 Facet)
}


def coerce_sequence(arr: np.ndarray, name: str,
                    target_T: int) -> np.ndarray:
    """Coerce a modality array to (N, target_T, F) float32.

    Handles either (N, T, F) or (N, F, T) input orientations and pads/truncates
    the time axis to ``target_T``.  Non-finite values are replaced with 0.
    """
    arr = np.asarray(arr)
    expected_f = EXPECTED_FEATURE_DIMS[name]
    if arr.ndim != 3:
        raise ValueError(
            f"{name}: expected 3D (N, T, F), got shape {arr.shape}"
        )
    n, dim1, dim2 = arr.shape

    # Auto-detect orientation: which axis matches the expected feature dim
    if dim2 == expected_f:
        # (N, T, F)
        pass
    elif dim1 == expected_f:
        # (N, F, T) -> transpose
        print(f"[preprocess]   {name}: transposing (N, F, T) -> (N, T, F)")
        arr = arr.transpose(0, 2, 1)
    else:
        raise ValueError(
            f"{name}: neither dim matches expected feature dim "
            f"({expected_f}); got shape ({dim1}, {dim2}). "
            f"Verify the pickle's modality dimensions."
        )

    n, T_src, F = arr.shape
    if T_src != target_T:
        if T_src > target_T:
            print(f"[preprocess]   {name}: truncating T={T_src} -> {target_T} "
                  f"(dropping {T_src - target_T} trailing frames)")
            arr = arr[:, :target_T, :]
        else:
            print(f"[preprocess]   {name}: zero-padding T={T_src} -> {target_T} "
                  f"(adding {target_T - T_src} trailing frames)")
            pad = np.zeros((n, target_T - T_src, F), dtype=arr.dtype)
            arr = np.concatenate([arr, pad], axis=1)

    arr = arr.astype(np.float32, copy=False)

    bad = ~np.isfinite(arr)
    n_bad = int(bad.sum())
    if n_bad > 0:
        pct = 100.0 * n_bad / arr.size
        print(f"[preprocess]   {name}: replacing {n_bad} non-finite values "
              f"({pct:.4f}%) with 0.0")
        arr[bad] = 0.0
    return arr


# ---------------------------------------------------------------------------
# Label coercion: anything reasonable -> binary {0, 1} int64
# ---------------------------------------------------------------------------

def labels_to_binary(raw: np.ndarray) -> np.ndarray:
    raw = np.asarray(raw)

    # Squeeze trailing singleton dim: (N, 1) -> (N,)
    if raw.ndim == 2 and raw.shape[1] == 1:
        raw = raw.squeeze(axis=1)

    # 2D one-hot or two-column score: argmax
    if raw.ndim == 2:
        if raw.shape[1] == 2:
            return np.argmax(raw, axis=1).astype(np.int64)
        raise ValueError(
            f"Got 2D label array with {raw.shape[1]} columns; expected "
            f"binary (one column or two-column one-hot/scores)."
        )

    # 1D integer: already class indices
    if np.issubdtype(raw.dtype, np.integer):
        u = np.unique(raw)
        if set(u.tolist()).issubset({0, 1}):
            return raw.astype(np.int64)
        raise ValueError(
            f"Integer labels outside {{0, 1}}: unique values {u.tolist()}"
        )

    # 1D float: threshold at 0.5
    if np.issubdtype(raw.dtype, np.floating):
        if raw.min() < 0 or raw.max() > 1:
            print(f"[preprocess]   WARNING: float labels in range "
                  f"[{raw.min():.3f}, {raw.max():.3f}]; thresholding at 0.5")
        return (raw >= 0.5).astype(np.int64)

    raise ValueError(
        f"Unrecognised label array dtype/shape: dtype={raw.dtype} shape={raw.shape}"
    )


# ---------------------------------------------------------------------------
# Per-feature z-score (fit on train pool, apply to all)
# ---------------------------------------------------------------------------

def fit_feature_zscore(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mu = arr.mean(axis=(0, 1)).astype(np.float32)
    sd = arr.std(axis=(0, 1)).astype(np.float32)
    sd = np.where(sd < 1e-6, np.float32(1.0), sd)
    return mu, sd


def apply_feature_zscore(arr: np.ndarray,
                          mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return ((arr - mu[None, None, :]) / sd[None, None, :]).astype(np.float32)


# ---------------------------------------------------------------------------
# Stratified train/cal split (same as MOSEI / IEMOCAP versions)
# ---------------------------------------------------------------------------

def stratified_train_cal_split(labels: np.ndarray, cal_size: int,
                               n_classes: int, seed: int
                               ) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    N = labels.shape[0]
    class_counts = np.bincount(labels, minlength=n_classes)
    print(f"[preprocess]   train-pool class hist: {class_counts.tolist()}")
    if any(c == 0 for c in class_counts):
        empty = [k for k, c in enumerate(class_counts) if c == 0]
        raise ValueError(f"Empty classes in train pool: {empty}; cannot stratify.")

    targets = (class_counts.astype(np.float64) * (cal_size / N)).astype(np.int64)
    targets = np.maximum(targets, 1)
    caps = class_counts // 2
    over = np.maximum(targets - caps, 0).sum()
    targets = np.minimum(targets, caps)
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
    ap.add_argument("--raw-pickle", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--cal-size", type=int, default=1800,
                    help="Total stratified calibration size carved from "
                         "(train + valid). Default 1800 gives ~257 per "
                         "subset across 7 modality subsets.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--target-seq-len", type=int, default=20,
                    help="Time-axis length to pad/truncate to. Must match "
                         "configs/datasets.yaml -> urfunny -> modality_shapes.")
    args = ap.parse_args()

    pkl  = args.raw_pickle.expanduser().resolve()
    out  = args.out_dir.expanduser().resolve()
    (out / "splits").mkdir(parents=True, exist_ok=True)

    print(f"[preprocess] raw_pickle     = {pkl}")
    print(f"[preprocess] out_dir        = {out}")
    print(f"[preprocess] target_seq_len = {args.target_seq_len}")

    data = load_urfunny_pickle(pkl)

    # ------------------------------------------------------------------
    # Coerce modalities + labels per split
    # ------------------------------------------------------------------
    print("[preprocess] shape coercion + NaN cleaning + label coercion...")
    coerced: Dict[str, Dict[str, np.ndarray]] = {}
    label_arrays: Dict[str, np.ndarray] = {}
    for c in ("train", "valid", "test"):
        coerced[c] = {}
        for m in ("text", "audio", "visual"):
            coerced[c][m] = coerce_sequence(
                _resolve_modality(data[c], m), m, args.target_seq_len)
        label_arrays[c] = labels_to_binary(_resolve_labels(data[c]))
        for m in ("text", "audio", "visual"):
            assert coerced[c][m].shape[0] == label_arrays[c].shape[0], \
                f"{c}/{m}: N mismatch with labels"

    print("[preprocess] split sizes:")
    for c in ("train", "valid", "test"):
        print(f"  {c:>6}: {label_arrays[c].shape[0]}  class_hist="
              f"{np.bincount(label_arrays[c], minlength=2).tolist()}")

    # ------------------------------------------------------------------
    # Build train pool = train + valid. Test stays separate.
    # ------------------------------------------------------------------
    print("[preprocess] building train pool = train + valid...")
    train_pool: Dict[str, np.ndarray] = {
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
    norm_stats: Dict[str, dict] = {}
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
        train_pool_labels, args.cal_size, n_classes=2, seed=args.seed,
    )
    test_idx = np.arange(n_train_pool, N_master, dtype=np.int64)
    assert set(tr_idx).isdisjoint(set(cal_idx)), "train/cal not disjoint"

    np.save(out / "splits" / "train_indices.npy",       tr_idx)
    np.save(out / "splits" / "calibration_indices.npy", cal_idx)
    np.save(out / "splits" / "test_indices.npy",        test_idx)

    cal_per_class = np.bincount(labels_all[cal_idx], minlength=2)
    per_subset = len(cal_idx) // 7   # M=3 -> 2^M - 1 = 7 non-empty subsets
    print(f"  train_indices       N={len(tr_idx)}    class_hist="
          f"{np.bincount(labels_all[tr_idx], minlength=2).tolist()}")
    print(f"  calibration_indices N={len(cal_idx)}  class_hist={cal_per_class.tolist()}")
    print(f"    -> per-subset cal at test time: ~{per_subset}  "
          f"(warn threshold = 50)")
    print(f"  test_indices        N={len(test_idx)}  class_hist="
          f"{np.bincount(labels_all[test_idx], minlength=2).tolist()}")

    if per_subset < 50:
        print(f"  WARNING: per-subset cal {per_subset} < 50 warn threshold; "
              f"consider raising --cal-size to {7 * 100}")

    # ------------------------------------------------------------------
    # Manifest
    # ------------------------------------------------------------------
    manifest = {
        "dataset": "urfunny",
        "modality_names": ["text", "audio", "visual"],
        "modality_shapes": {
            "text":   [args.target_seq_len, EXPECTED_FEATURE_DIMS["text"]],
            "audio":  [args.target_seq_len, EXPECTED_FEATURE_DIMS["audio"]],
            "visual": [args.target_seq_len, EXPECTED_FEATURE_DIMS["visual"]],
        },
        "num_modalities": 3,
        "num_classes": 2,
        "label_scheme": "binary humor / not humor",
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
