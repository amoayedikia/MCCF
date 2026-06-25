# Run UR-FUNNY — quick start

This zip is a **drop-in replacement** for `~/mccf_modules_1_to_8/` on
`medical-vm`. The IEMOCAP files from the previous bundle are removed;
the IEMOCAP loader/config blocks in `mccf/data/loaders.py`,
`configs/datasets.yaml`, and `configs/encoders.yaml` are left as
harmless dead code that no trainer config references.

What's new compared to the original repo:

- `aggregate_seeds.py` — fixes the missing `per_subset_accuracy` collection
  (backward-compatible with old MOSEI / AVMNIST per-seed JSONs).
- `mccf/data/loaders.py` — new `URFUNNYLoader` class + registry entry.
- `configs/datasets.yaml` — new `urfunny` block.
- `configs/encoders.yaml` — new `urfunny` encoder block.
- `configs/trainer_urfunny.yaml`
- `scripts/preprocess_urfunny.py`
- `scripts/make_urfunny_figures.py`
- `run_seed_sweep_urfunny.sh`
- `watch_and_shutdown_urfunny.sh`
- `section4_rewrite_urfunny.tex` *(for the paper on the Mac, not the VM)*

The MCCF library outside `loaders.py`, the training script, and the
baselines harness are unchanged. The `evaluation.baselines` block in
`configs/trainer_urfunny.yaml` already lists all three comparison
methods (`mbt_temperature`, `mbt_split_cp`, `tmc`), so they run
automatically inside each per-seed `scripts/train_mccf.py` call.

---

## On the VM

```bash
# 1. Unpack — this zip contains a top-level urfunny_drop_in/ folder
cd ~
mv mccf_modules_1_to_8 mccf_modules_1_to_8.bak.urfunny    # safe backup
unzip urfunny_drop_in.zip
mv urfunny_drop_in mccf_modules_1_to_8
cd mccf_modules_1_to_8

# 2. Acquire UR-FUNNY data. MultiBench distributes it as a humor pickle.
mkdir -p ~/data/urfunny/raw
# Easiest path (clone MultiBench, run its affect data fetcher):
cd ~
git clone https://github.com/pliang279/MultiBench.git
cd MultiBench
pip install -e .
# The affect get_data fetches mosi / mosei / humor / sarcasm pickles
# into ~/data by default. Inspect datasets/affect/get_data.py and run:
python -c "
from datasets.affect.get_data import get_dataloader
get_dataloader('/home/alirezamoayedikia/data/urfunny/raw/humor.pkl',
               robust_test=False, max_pad=True, task='classification',
               data_type='humor')
"
# If MultiBench's data fetch hardcodes a URL that's stale, search the
# repo for 'humor.pkl' references and follow the manual download steps
# in MultiBench/datasets/affect/README.md.

# 3. Preprocess
cd ~/mccf_modules_1_to_8
python scripts/preprocess_urfunny.py \
    --raw-pickle ~/data/urfunny/raw/humor.pkl \
    --out-dir    ~/data/urfunny/preprocessed \
    --cal-size 1800 --seed 42

# 4. Launch the 5-seed sweep in tmux
tmux new -s urfunny_sweep
cd ~/mccf_modules_1_to_8
bash run_seed_sweep_urfunny.sh
# Ctrl-b d   to detach

# 5. Launch the auto-shutdown watcher in a SEPARATE tmux session
tmux new -s urfunny_watcher
cd ~/mccf_modules_1_to_8
bash watch_and_shutdown_urfunny.sh
# Ctrl-b d   to detach
```

The sweep takes roughly **2 h per seed × 5 seeds ≈ 10 h** on an L4
(UR-FUNNY is smaller than IEMOCAP would have been — ~16K vs ~12K
samples but only M=3). The sweep is **idempotent** — if killed,
re-run it; seeds whose `summary.json` exists are skipped.

The watcher polls `results/` every 2 min, runs `aggregate_seeds.py`
when all 5 seeds have a `summary.json`, then `sudo shutdown -h now`.

---

## Defaults that may need a tweak

- **`dataset.root` in `configs/trainer_urfunny.yaml`** is hard-coded
  to `/home/alirezamoayedikia/data/urfunny/preprocessed`. If your
  username/path differs, edit that one line before running the sweep.
- **`--target-seq-len 20`** is the default and matches the MultiBench
  UR-FUNNY build used for the reported 5-seed results (T=20). If your
  pickle's time axis differs you will see `truncating` / `zero-padding`
  lines in the preprocessor output; update `configs/datasets.yaml ->
  urfunny -> modality_shapes` and the `--target-seq-len` flag together.
- **Audio dim 81 / visual dim 371** are the verified UR-FUNNY MultiBench
  dimensions (COVAREP-81, OpenFace2-371) and differ from MOSEI. The
  earlier 75-d visual / T=50 assumption was incorrect; the configs,
  `scripts/preprocess_urfunny.py` (`EXPECTED_F`), and the backbone
  `mbt.yaml` urfunny block are all patched to these values. The
  preprocessor rejects a pickle whose shapes don't match, so a mismatch
  flags a wrong/MOSEI source rather than a silent error.

---

## After the sweep — figures

```bash
python scripts/make_urfunny_figures.py \
    --results-dir results \
    --out-dir     figures_urfunny
```

Outputs `fig_urfunny_per_subset_coverage.pdf`,
`fig_urfunny_training_curve.pdf`,
`fig_urfunny_vacuity_vs_accuracy.pdf` — the three figures the paper
section references.

---

## Bibliography

`section4_rewrite_urfunny.tex` references one new bibitem to add to
`paper1-v3.tex`:

```latex
\bibitem{hasan2019urfunny}
M.K.~Hasan, W.~Rahman, A.~Bagher Zadeh, J.~Zhong, M.I.~Tanveer,
L.-P.~Morency, and M.E.~Hoque,
``{UR-FUNNY}: A multimodal language dataset for understanding humor,''
in \emph{Proc. Conference on Empirical Methods in Natural Language
Processing (EMNLP)}, 2019.
```
