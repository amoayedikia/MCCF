"""
Preprocess AVMNIST raw data into the .npy layout that
``mccf.data.loaders`` expects (see ``MCCF_Module_Specifications.md``,
Section 1, "Storage convention").

Usage:
    python scripts/preprocess_avmnist.py \
        --raw-dir ~/data/avmnist/raw \
        --out-dir ~/data/avmnist/preprocessed \
        [--cal-size 5000] [--seed 42]

Handles two raw image layouts:
  (a) MultiBench:  image arrays are (N, 784) float (PCA-residual, std ~35).
  (b) Vanilla:     image arrays are (N, 28, 28) uint8 in [0, 255].

Normalisation:
  - image: GLOBAL z-score using train-set statistics, applied to all splits.
  - audio: PER-SAMPLE z-score (standard for spectrograms).

Output layout:
    out-dir/
    ├── image.npy            (N_total, 1, 28, 28)   float32
    ├── audio.npy            (N_total, 1, 112, 112) float32
    ├── labels.npy           (N_total,)             int64
    ├── presence.npy         (N_total, 2)           bool   (all-True for AVMNIST;
                                                            modality dropout is
                                                            applied at training
                                                            time by MaskSampler)
    ├── manifest.json
    └── splits/
        ├── train_indices.npy        int64 -- subset of [0, N_train_raw)
        ├── calibration_indices.npy  int64 -- subset of [0, N_train_raw), disjoint
        └── test_indices.npy         int64 -- [N_train_raw, N_total)

Master arrays concatenate raw train (first N_train_raw entries) and raw test.
Index files select disjoint subsets. The trainer carves a validation split
out of train at run time via ``training.val_fraction`` (no val.npy here).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Raw I/O
# ---------------------------------------------------------------------------

def _find(root: Path, candidates):
    for name in candidates:
        p = root / name
        if p.exists():
            return p
    raise FileNotFoundError(
        f"None of {candidates} found under {root}. Check raw AVMNIST layout."
    )


def load_avmnist_raw(raw_dir: Path):
    img_tr = np.load(_find(raw_dir, [
        "image/train_data.npy", "image/train.npy", "image_train.npy",
    ]))
    img_te = np.load(_find(raw_dir, [
        "image/test_data.npy", "image/test.npy", "image_test.npy",
    ]))
    aud_tr = np.load(_find(raw_dir, [
        "audio/train_data.npy", "audio/train.npy", "audio_train.npy",
    ]))
    aud_te = np.load(_find(raw_dir, [
        "audio/test_data.npy", "audio/test.npy", "audio_test.npy",
    ]))
    lbl_tr = np.load(_find(raw_dir, [
        "train_labels.npy", "labels/train.npy", "train_label.npy",
    ]))
    lbl_te = np.load(_find(raw_dir, [
        "test_labels.npy", "labels/test.npy", "test_label.npy",
    ]))
    return img_tr, img_te, aud_tr, aud_te, lbl_tr, lbl_te


# ---------------------------------------------------------------------------
# Shape coercion + normalisation
# ---------------------------------------------------------------------------

def to_image_chw(x: np.ndarray) -> torch.Tensor:
    """Raw image array -> (N, 1, 28, 28) float32 (no statistical normalisation)."""
    arr = np.asarray(x)
    if arr.ndim == 2 and arr.shape[1] == 28 * 28:
        arr = arr.reshape(-1, 28, 28)
    elif not (arr.ndim == 3 and arr.shape[1:] == (28, 28)):
        raise ValueError(
            f"Unexpected image array shape {x.shape}; expected (N, 784) or (N, 28, 28)"
        )
    arr = arr.astype(np.float32, copy=False)
    if x.dtype == np.uint8:
        arr = arr / 255.0
    return torch.from_numpy(arr).unsqueeze(1).contiguous()


def to_audio_chw(x: np.ndarray) -> torch.Tensor:
    """Raw audio array -> (N, 1, 112, 112) float32 (no normalisation)."""
    arr = np.asarray(x).astype(np.float32, copy=False)
    if not (arr.ndim == 3 and arr.shape[1:] == (112, 112)):
        raise ValueError(
            f"Unexpected audio array shape {x.shape}; expected (N, 112, 112)"
        )
    return torch.from_numpy(arr).unsqueeze(1).contiguous()


def fit_global_zscore(t: torch.Tensor):
    mu = float(t.mean())
    sd = float(t.std())
    if sd < 1e-6:
        sd = 1.0
    return mu, sd


def apply_global_zscore(t: torch.Tensor, mu: float, sd: float) -> torch.Tensor:
    return ((t - mu) / sd).contiguous()


def per_sample_zscore(t: torch.Tensor) -> torch.Tensor:
    mu = t.mean(dim=(1, 2, 3), keepdim=True)
    sd = t.std(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)
    return ((t - mu) / sd).contiguous()


# ---------------------------------------------------------------------------
# Stratified split of the train pool into (train, calibration)
# ---------------------------------------------------------------------------

def stratified_train_cal_split(labels: np.ndarray, cal_size: int,
                               n_classes: int, seed: int):
    rng = np.random.default_rng(seed)
    cal_idx, tr_idx = [], []
    per_class_cal = cal_size // n_classes
    for k in range(n_classes):
        ck = np.where(labels == k)[0]
        rng.shuffle(ck)
        cal_idx.extend(ck[:per_class_cal])
        tr_idx.extend(ck[per_class_cal:])
    return (
        np.array(sorted(tr_idx), dtype=np.int64),
        np.array(sorted(cal_idx), dtype=np.int64),
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cal-size", type=int, default=5000,
                    help="Stratified calibration set size, carved from the train pool")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    (out_dir / "splits").mkdir(parents=True, exist_ok=True)

    print(f"[preprocess] raw_dir = {raw_dir}")
    print(f"[preprocess] out_dir = {out_dir}")

    img_tr, img_te, aud_tr, aud_te, lbl_tr, lbl_te = load_avmnist_raw(raw_dir)
    print("[preprocess] raw shapes:")
    print(f"  image train {img_tr.shape} ({img_tr.dtype})")
    print(f"  image test  {img_te.shape} ({img_te.dtype})")
    print(f"  audio train {aud_tr.shape} ({aud_tr.dtype})")
    print(f"  audio test  {aud_te.shape} ({aud_te.dtype})")
    print(f"  label train {lbl_tr.shape} ({lbl_tr.dtype})")
    print(f"  label test  {lbl_te.shape} ({lbl_te.dtype})")

    n_tr = lbl_tr.shape[0]
    n_te = lbl_te.shape[0]
    if not (img_tr.shape[0] == aud_tr.shape[0] == n_tr):
        sys.exit("ERROR: train modality/label counts mismatch")
    if not (img_te.shape[0] == aud_te.shape[0] == n_te):
        sys.exit("ERROR: test modality/label counts mismatch")

    classes = sorted(set(lbl_tr.tolist()) | set(lbl_te.tolist()))
    if classes != list(range(len(classes))):
        sys.exit(f"ERROR: labels must be 0-indexed contiguous; got {classes}")
    K = len(classes)
    print(f"[preprocess] num_classes K = {K}")

    print("[preprocess] shape coercion...")
    img_tr_t = to_image_chw(img_tr)
    img_te_t = to_image_chw(img_te)
    aud_tr_t = to_audio_chw(aud_tr)
    aud_te_t = to_audio_chw(aud_te)
    assert img_tr_t.shape[1:] == (1, 28, 28)
    assert img_te_t.shape[1:] == (1, 28, 28)
    assert aud_tr_t.shape[1:] == (1, 112, 112)
    assert aud_te_t.shape[1:] == (1, 112, 112)

    img_mu, img_sd = fit_global_zscore(img_tr_t)
    print(f"[preprocess] image global z-score: mu={img_mu:.4f} sd={img_sd:.4f}")
    img_tr_t = apply_global_zscore(img_tr_t, img_mu, img_sd)
    img_te_t = apply_global_zscore(img_te_t, img_mu, img_sd)

    print("[preprocess] audio per-sample z-score")
    aud_tr_t = per_sample_zscore(aud_tr_t)
    aud_te_t = per_sample_zscore(aud_te_t)

    # Concatenate train + test into master arrays. Train comes first so
    # train_indices come from [0, n_tr) and test_indices come from [n_tr, N_total).
    print("[preprocess] concatenating master arrays...")
    image_all  = torch.cat([img_tr_t, img_te_t], dim=0).numpy()
    audio_all  = torch.cat([aud_tr_t, aud_te_t], dim=0).numpy()
    labels_all = np.concatenate([lbl_tr.astype(np.int64), lbl_te.astype(np.int64)])
    N_total = image_all.shape[0]
    presence_all = np.ones((N_total, 2), dtype=bool)

    print(f"  image.npy    shape={image_all.shape}    dtype={image_all.dtype}")
    print(f"  audio.npy    shape={audio_all.shape}    dtype={audio_all.dtype}")
    print(f"  labels.npy   shape={labels_all.shape}   dtype={labels_all.dtype}")
    print(f"  presence.npy shape={presence_all.shape} dtype={presence_all.dtype}")

    np.save(out_dir / "image.npy",    image_all)
    np.save(out_dir / "audio.npy",    audio_all)
    np.save(out_dir / "labels.npy",   labels_all)
    np.save(out_dir / "presence.npy", presence_all)

    # Stratified train/cal split of the train pool. Test is everything else.
    print(f"[preprocess] stratified train/cal split (cal_size={args.cal_size}, seed={args.seed})...")
    tr_idx, cal_idx = stratified_train_cal_split(lbl_tr, args.cal_size, K, args.seed)
    test_idx = np.arange(n_tr, N_total, dtype=np.int64)
    assert len(set(tr_idx).intersection(set(cal_idx))) == 0, "train/cal not disjoint"

    splits_dir = out_dir / "splits"
    np.save(splits_dir / "train_indices.npy",       tr_idx)
    np.save(splits_dir / "calibration_indices.npy", cal_idx)
    np.save(splits_dir / "test_indices.npy",        test_idx)

    print(f"  train_indices       N={len(tr_idx)}  class_hist="
          f"{np.bincount(labels_all[tr_idx], minlength=K).tolist()}")
    print(f"  calibration_indices N={len(cal_idx)} class_hist="
          f"{np.bincount(labels_all[cal_idx], minlength=K).tolist()}")
    print(f"  test_indices        N={len(test_idx)} class_hist="
          f"{np.bincount(labels_all[test_idx], minlength=K).tolist()}")

    manifest = {
        "dataset": "avmnist",
        "modality_names": ["image", "audio"],
        "modality_shapes": {"image": [1, 28, 28], "audio": [1, 112, 112]},
        "num_modalities": 2,
        "num_classes": K,
        "N_total": int(N_total),
        "splits": {
            "train":       int(len(tr_idx)),
            "calibration": int(len(cal_idx)),
            "test":        int(len(test_idx)),
        },
        "seed": args.seed,
        "normalisation": {
            "image": {
                "scheme": "global z-score with train statistics",
                "mean": img_mu, "std": img_sd,
            },
            "audio": {"scheme": "per-sample z-score"},
        },
    }
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[preprocess] wrote {out_dir / 'manifest.json'}")
    print("[preprocess] done.")


if __name__ == "__main__":
    main()
