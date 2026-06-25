# MCCF — Current status (post-UR-FUNNY merge)

> This block was prepended on the UR-FUNNY merge. The original
> post-AVMNIST handoff follows below for historical context; where the
> two disagree, this block is authoritative.

**Benchmarks (methods paper):**
- synthetic — done (5 seeds)
- AVMNIST (M=2, K=10) — done (5 seeds)
- CMU-MOSEI (M=3, K=7) — done (5 seeds)
- UR-FUNNY (M=3, K=2) — **done (5 seeds)**

**UR-FUNNY 5-seed headline (target coverage 0.90):**
- MCCF marginal coverage 0.9019 ± 0.0089
- MCCF full-modality accuracy 0.6072 ± 0.0461 (TMC 0.5902, MBT-Temp 0.5883 — MCCF on top)
- MCCF marginal accuracy 0.5762 ± 0.0192
- Per-subset coverage spread 0.0854 ± 0.0113
- RQ2 framing note: report full vs partial coverage as separate columns.
  MCCF full 0.9072 / partial 0.9009 are statistically identical
  (systematic gap 0.006); Split-CP full 0.9015 / partial 0.9509 over-covers
  partial subsets by ~5 pts (systematic gap 0.049). The per-seed-averaged
  |full-partial| gap (0.0316 MCCF) is noise-inflated by the tiny binary
  full-modality bucket — do NOT cite it as the headline.

**Tooling changes in this merge:**
- `aggregate_seeds.py` now aggregates Split-CP `full_modality_coverage` /
  `partial_modality_coverage` and emits `full_minus_partial_gap` for both
  MCCF and Split-CP (kills the previous `NaN`; empty metrics serialise as
  `null`, JSON is `allow_nan=False`). Re-run with the same
  `--results-dir/--pattern/--out` interface.
- UR-FUNNY feature dimensions corrected to the verified MultiBench build:
  visual = 371-d OpenFace2 (was 75), T = 20 (was 50). Patched in
  `configs/datasets.yaml`, `configs/encoders.yaml`,
  `scripts/preprocess_urfunny.py` (`EXPECTED_F`, default `--target-seq-len`),
  and documented in `RUN_URFUNNY.md`.
- `configs/mbt.yaml` gained the required `urfunny` block (M=3, dim 256).

**Paper state:** `paper1-v3.tex` Section 4 currently covers synthetic +
AVMNIST + CMU-MOSEI. `section4_rewrite_urfunny.tex` holds the UR-FUNNY
subsection with blue placeholders to fill from `aggregate_urfunny.json`.

---

# MCCF — Handoff for next-dataset chat (post-AVMNIST)

**Last session ended**: AVMNIST 5-seed sweep complete, paper-quality subsection drafted (`avmnist_subsection.tex`).
**Recommended next step**: CMU-MOSEI preprocessing + single-seed sanity train.
**Open this in a new Claude chat after uploading**: this file alongside `paper1-v2.tex`, `MCCF_Module_Specifications.md`, and `references.bib` should give the next session full context.

---

## 1. Project overview

Ali (Swinburne University) is producing a dual-paper publication built around the **MCCF (Modality-Conditioned Conformal Fusion)** framework:

- **Methods paper** (TPAMI or Information Fusion target): MCCF as a domain-agnostic contribution. Empirical validation on four multimodal benchmarks: synthetic (done), AVMNIST (done), CMU-MOSEI (next), IEMOCAP, MM-IMDb (last, multi-label).
- **Application paper** (Medical Image Analysis target): MCCF applied to Alzheimer's diagnosis with NACC + ADNI.

MCCF combines four technical components:
1. Multimodal Bottleneck Transformer (MBT) backbone for cross-modal fusion
2. Per-modality Evidential Deep Learning (EDL) Dirichlet heads
3. Dempster-Shafer (DS) combination of per-modality evidence
4. Mondrian conformal calibration producing prediction sets with formal group-conditional coverage guarantees under arbitrary modality absence

The headline claim is the **per-subset coverage property**: at target miscoverage $\alpha$, MCCF holds coverage close to $1-\alpha$ for every modality-presence pattern in the test distribution. A marginal split-conformal layer applied to the same backbone under-covers any individual subset that is under-represented in the calibration set.

---

## 2. What's done

### 2.1 Code (8 modules, all tests passing on CUDA L4)

- All eight MCCF modules implemented (data, encoders, MBT, EDL, DS, loss, conformal, harness)
- Module structure under `~/mccf_modules_1_to_8/` on the GCP VM
- Full pytest suite: **143 passed, 1 skipped** (Test 11 needs real data)
- Configs split across `configs/{datasets,encoders,mbt,loss,conformal,trainer_*}.yaml`
- The existing `mccf/encoders/image.py` already provides a built-in `small_cnn` backbone via `ImageEncoder` -- no extra encoder class needed for AVMNIST or future small-image tasks

### 2.2 Synthetic experiments (5 seeds, in `paper1-v2.tex`)

- MCCF marginal coverage: **0.9072 ± 0.0067**
- MBT + Split-CP marginal coverage: **0.8528 ± 0.0196** (under-covers by 4.7%)
- All 15 non-empty presence subsets covered without underpopulation
- Already written up as the "synthetic validation" subsection in `paper1-v2.tex`

### 2.3 AVMNIST experiments — completed this session

Five-seed sweep on the run-4 (v3) config. Headline numbers:

| Method | Test accuracy (full mod.) | Marginal coverage | Marginal set size | Per-subset cov. spread |
|---|---|---|---|---|
| MBT + Temperature | 0.7062 ± 0.0021 | -- | -- | -- |
| TMC | 0.7164 ± 0.0024 | -- | -- | -- |
| MBT + Split-CP | -- | 0.7424 ± 0.0030 | 1.79 ± 0.03 | **0.226 ± 0.012** |
| **MCCF (ours)** | 0.7130 ± 0.0055 | **0.8902 ± 0.0035** | 5.65 ± 0.02 | **0.018 ± 0.003** |

MCCF per-subset coverage: $(T,T)=0.8929$, $(T,F)=0.8887$, $(F,T)=0.8889$, all within ±1.5 percentage points of the 0.90 target. Split-CP's spread of 22.6 points (full vs. partial) is the contrast the paper hangs on.

**Subsection written**: `avmnist_subsection.tex` -- drop into the Experimental Results section of `paper1-v2.tex`. Requires four figures (also generated): `fig_avmnist_per_subset_coverage.pdf`, `fig_avmnist_training_curve.pdf`, `fig_avmnist_loss_components.pdf`, `fig_avmnist_vacuity_vs_accuracy.pdf`.

---

## 3. AVMNIST recipe details (for replicating on other datasets)

### 3.1 Final hyperparameters (`configs/trainer_avmnist.yaml`)

These took **four iterations** to converge on. Reproduce on a new dataset only after a single-seed sanity train confirms accuracy is not catastrophically below the MBT-Temperature baseline.

```yaml
loss:
  lambda_kl_max: 0.01          # Critical -- the default 1.0 from loss.yaml destroys
                               # accuracy on K=10 problems. Probably should be tuned
                               # per dataset roughly as 0.1/K.
  lambda_set: 0.01
  lambda_div: 0.1
  annealing_length: 30         # Slow ramp, lets EDL fit before KL bites
  use_conftr_from_epoch: 999   # ConfTr OFF for the initial result; can revisit.
evidential:
  activation: softplus         # Spec-recommended; smoother gradients than relu
training:
  num_epochs: 50
  batch_size: 256
  learning_rate: 0.0003
  warmup_epochs: 5
  p_mod: 0.2                   # Modality dropout. With M=2 and p_mod=0.5, the model
                               # spends 2/3 of training on single-modality batches,
                               # which caps fusion-time accuracy. p_mod=0.2 better.
```

### 3.2 MBT override per dataset (`configs/mbt.yaml`)

Default is the published 12-layer MBT-Large. For AVMNIST we used a much smaller backbone matched to the small input resolution:

```yaml
avmnist:
  num_modalities: 2
  embedding_dim: 128
  num_layers: 6              # 12 for ImageNet-scale; 6 for AVMNIST-scale
  fusion_start_layer: 4
  num_bottleneck_tokens: 4
  num_heads: 4
```

For CMU-MOSEI (sequence-feature inputs, embedding_dim=256) the default 12-layer MBT is likely fine; sequence-of-features inputs at 256-dim benefit from deeper attention. If a single-seed run reveals under-fitting, halve depth as we did for AVMNIST.

### 3.3 Loss-debug pattern (memorise this for next datasets)

If MCCF underperforms its MBT-Temperature ablation by more than ~3% accuracy:

- Check `train_kl` trajectory. If it collapses to <0.1 within 5 epochs, KL is dominating. Reduce `lambda_kl_max` by 5--10×.
- Check `per_subset_mean_vacuity` on the full-modality subset. If >0.5, the model is reporting "I don't know" because KL forces it. Same fix.
- Check `train_edl` plateau. If stuck at ~0.85 on K=10, the model isn't learning; this is the symptom of the above.

### 3.4 Preprocessing pattern

The `mccf.data.loaders` module expects the **monolithic `.npy` + indices layout** described in `mccf/data/loaders.py`:

```
<root>/
├── <modality1>.npy        # (N_total, *shape1) float32
├── <modality2>.npy        # (N_total, *shape2)
├── ...
├── labels.npy             # (N_total,) int64
├── presence.npy           # (N_total, M) bool
└── splits/
    ├── train_indices.npy        # int64
    ├── calibration_indices.npy
    └── test_indices.npy
```

Train + test pools concatenate into one master array per modality; index files select disjoint subsets. No `val` subset -- the trainer carves it from train via `training.val_fraction: 0.1`. For AVMNIST this gave train=55k / cal=5k / test=10k after a stratified split. The current `scripts/preprocess_avmnist.py` is the template for future preprocessing scripts.

---

## 4. Infrastructure state

### 4.1 GCP VM (still running, leave it)

- Instance: `mccf-vm` in zone `us-central1-a`
- Machine: `g2-standard-8` (8 vCPU, 32 GB RAM, 1× NVIDIA L4 24 GB)
- Image: `pytorch-2-9-cu129-ubuntu-2204-nvidia-580`
- Repo at `~/mccf_modules_1_to_8/`
- Data root: `~/data/<dataset>/{raw,preprocessed}/`
- Results: `~/mccf_modules_1_to_8/results/`

**Stop with** `gcloud compute instances stop mccf-vm --zone=us-central1-a` from the **Mac**, not from inside the SSH session.

### 4.2 Known environment quirk: LD_LIBRARY_PATH

PyTorch 2.11.0+cu129 was installed without bundled NVIDIA libs; we installed the nvidia-* PyPI wheels and added an activate.d hook:

```bash
$CONDA_PREFIX/etc/conda/activate.d/torch_nvidia_libs.sh
```

It sets `LD_LIBRARY_PATH` to all `site-packages/nvidia/*/lib` paths so PyTorch's expected cuDNN 9.x and cuBLASLt are found. **If a fresh SSH session breaks with `Cannot load symbol cublasLtCreate`**, the hook didn't fire -- run `conda deactivate && conda activate base` and retry.

### 4.3 Sweep wrapper

`run_seed_sweep_avmnist.sh` and `aggregate_seeds.py` are the templates for future-dataset sweeps. Both are now in the repo root. They:

- Generate `configs/trainer_<dataset>_seed<N>.yaml` per seed by patching `seed`, `experiment.name`, `experiment.output_dir`
- Run training with `python -u ... | tee <log>` (unbuffered)
- Idempotent restart: skip seeds whose `summary.json` already exists
- Aggregate via argparse `--results-dir`, `--pattern`, `--out`

**Known footgun**: the repo previously contained an older `aggregate_seeds.py` hardcoded to synthetic. The current `aggregate_seeds.py` in the repo root is the argparse-based replacement -- verify with `grep -c add_argument aggregate_seeds.py` (expect 3) before relying on it.

### 4.4 Buffering / tmux

For long sweeps, **always use `python -u`** in the launch command. Without it, `tee` block-buffers stdout in 4 KB chunks and you can't tell whether training is alive without `nvidia-smi`. tmux is recommended for sweeps over 4 hours so SSH disconnections don't lose work; for shorter sanity runs in an SSH session that stays connected, it's optional.

---

## 5. Next dataset: CMU-MOSEI

### 5.1 Dataset facts

- 3 modalities: text (GloVe-300, seq len 50), audio (COVAREP-74, seq len 50), visual (Facet-35, seq len 50)
- K = 7 (Likert sentiment buckets); also exists as binary, K=2 -- use the 7-class variant for the methods paper
- $2^3 - 1 = 7$ non-empty presence subsets at test time. Calibration set of ~5k splits to ~700 per subset -- well above the 50-sample warning threshold.
- Source: CMU-MultimodalSDK (https://github.com/CMU-MultiComp-Lab/CMU-MultimodalSDK) provides pre-extracted features (~5 GB)
- The dataset config entry already exists in `configs/datasets.yaml` under `cmu_mosei:` with the right shapes -- no schema work needed.
- The encoder config already exists in `configs/encoders.yaml` under `cmu_mosei:` (three TabularEncoders with `time_pool: mean`, all projecting to embedding_dim=256). The synthetic MBT path matches this.

### 5.2 What the next chat should do

In order:

1. **Verify the L4 VM env is still working** (start it; run the Conv2d smoke test; confirm `LD_LIBRARY_PATH` is set).
2. **Download CMU-MOSEI pre-extracted features** to `~/data/cmu_mosei/raw/`. The CMU-MultimodalSDK has the standard download recipe; the modality_files entries in `configs/datasets.yaml` expect filenames `text.npy`, `audio.npy`, `visual.npy`, `labels.npy`, `presence.npy` plus `splits/{train,calibration,test}_indices.npy`.
3. **Write `scripts/preprocess_cmu_mosei.py`** mirroring the structure of `preprocess_avmnist.py`. Key differences vs AVMNIST:
   - Three modalities, not two
   - All modalities are float pre-extracted features (no uint8 normalisation issue)
   - Sequence shape (50, F) -- the encoder applies `time_pool: mean` so the preprocess just needs to coerce dtype/shape and z-score per feature
   - **Stratified split must respect the 7-class label distribution**, which has heavy imbalance in the wild -- check the class histogram in the sanity check; if any class has fewer than ~100 cal samples, increase cal_size or merge minor classes (note in the paper which variant we use)
4. **Write `configs/trainer_cmu_mosei.yaml`** using the AVMNIST v3 recipe as the starting point. Likely starting hyperparameters:
   - `lambda_kl_max: 0.015` (7 classes → smaller than AVMNIST's 0.01 by ~10/7 inverse-scaling on K)
   - `p_mod: 0.3` (3 modalities → slightly higher than AVMNIST's 0.2; with M=3, p=0.3 still rejects roughly 3% of masks)
   - MBT depth: start with the default 12-layer config from `mbt.yaml` (sequence-feature inputs handle deeper attention well); reduce only if accuracy is poor
   - `num_epochs: 50` (CMU-MOSEI is small in samples but sequence features make it information-dense)
5. **Single-seed sanity train**. Check the same metrics as the AVMNIST debugging loop:
   - MCCF marginal accuracy roughly within 5% of MBT-Temperature baseline
   - Per-subset coverage approximately 0.90 across all 7 subsets
   - No NaN, no `train_kl` collapse, no `mean_vacuity > 0.5` on full-modality
6. **5-seed sweep + aggregate**. Use the sweep wrapper, adapt to `mccf_cmu_mosei_seed_*`. Wall time estimate: 1.5--2× AVMNIST per seed (more modalities = more encoder ops; but smaller sample count). Roughly 4--6 hours per seed × 5 = ~25--30 hours total. Plan a 2-day overnight window.
7. **Write `cmu_mosei_subsection.tex`** mirroring the structure of the AVMNIST subsection. Tabular structure is identical; figure set is the same four plots (per-subset coverage with 7 subsets instead of 3, training curve, loss components, vacuity-accuracy).

### 5.3 What to watch for on CMU-MOSEI specifically

- **Class imbalance**: the 7-bucket Likert distribution is right-skewed; the calibration set may have a tail subset with very few samples per (subset × class) cell. The Mondrian theory only requires sample count per subset, not per (subset × class), so this should be fine, but the per-class accuracy table will show the imbalance.
- **Sequence features are pre-extracted**: no need to load a pretrained text encoder; the TabularEncoder pipeline handles it directly.
- **Marginal Split-CP may under-cover less dramatically than on AVMNIST** because the 7-subset average dilutes the under-covered ones. Don't expect a 22-point spread; expect maybe 5--10. Still meaningful.
- **MCCF's set-size cost will be visible across more subsets**. Each prediction set will have varying size across the 7 subsets, reflecting which combinations carry less information. Worth a paragraph in the subsection.

---

## 6. Things to NOT touch on the next dataset

These were already debugged for AVMNIST and the lessons transfer:

- ✅ The `mccf/encoders/cnn.py` file does **not need to be re-added** (AVMNIST-only artifact; CMU-MOSEI uses TabularEncoder)
- ✅ The base data layout (master `.npy` + index files) is fixed
- ✅ The aggregate_seeds.py is now correct (argparse-based, dataset-agnostic)
- ✅ The LD_LIBRARY_PATH activate hook persists across sessions
- ✅ Don't re-derive the loss scheduling -- $\lambda_{\mathrm{KL,max}}$ scales roughly as $0.1/K$; ConfTr stays off for first runs
- ✅ Don't add ResNet or large pretrained encoders unless the simple TabularEncoder baseline is already producing good MBT-Temperature accuracy

---

## 7. Outstanding things from earlier sessions (not blocking)

- The Equation 3 fix in `paper1-v2.tex` (DS combination transcription error → corrected to TMC form `(α-1)(α-1)/K + α + α - 1`) was applied as a code fix; the LaTeX may still have the original wording. Worth a pass when the methods paper is otherwise ready.
- The `rng_state` portability fix in `mccf/harness/trainer.py` is in place; this needs a one-line revisit later to use `map_location='cpu'` for the whole checkpoint payload (current `.cpu().to(torch.uint8)` patch is correct but localised).
- `MIA_MCCF.tex` application paper: Introduction, Related Work, Method drafted. Real-data results pending. Not blocking the methods paper.

---

## 8. Suggested first prompt for the new chat

> I'm continuing my MCCF research. AVMNIST is done; I have a 5-seed result with MCCF achieving per-subset coverage spread 0.018 vs Split-CP's 0.226 at the 0.90 target. Please read the attached `MCCF_HANDOFF.md` for the full state, plus `paper1-v2.tex` and `MCCF_Module_Specifications.md` from project knowledge. I want to start CMU-MOSEI next, following the recipe in section 5.2 of the handoff. First step: confirm L4 VM is up, then download CMU-MultimodalSDK pre-extracted features.

---

**End of handoff.**
