# MCCF Reference Implementation (Modules 1-8)

Reference implementation for the MCCF (Modality-Conditioned Conformal Fusion)
methods paper. All eight modules implemented:

* **Module 1** -- Data and Masking Utilities (`mccf.data`)
* **Module 2** -- Modality Encoders (`mccf.encoders`)
* **Module 3** -- Multimodal Bottleneck Transformer (MBT) Backbone (`mccf.backbone`)
* **Module 4** -- Evidential Heads (`mccf.evidential`)
* **Module 5** -- Dempster-Shafer Combiner (`mccf.combiner`)
* **Module 6** -- Loss Functions (`mccf.loss`)
* **Module 7** -- Mondrian Conformal Calibrator (`mccf.conformal`)
* **Module 8** -- Training and Evaluation Harness (`mccf.harness`)

## Layout

```
mccf/
├── __init__.py
├── data/                     # Module 1
│   ├── __init__.py           # public API
│   ├── masking.py            # enumerate_subsets, MaskSampler
│   ├── dataset.py            # MultiModalDataset
│   └── loaders.py            # per-dataset loaders
├── encoders/                 # Module 2
│   ├── __init__.py           # public API
│   ├── base.py               # ModalityEncoder abstract base
│   ├── tabular.py            # TabularEncoder (with optional time-pool)
│   ├── sequence.py           # SequenceEncoder
│   ├── image.py              # ImageEncoder (torchvision + small_cnn)
│   ├── bank.py               # MultiModalEncoderBank
│   └── factory.py            # build_encoder, build_bank_from_config
├── backbone/                 # Module 3
│   ├── __init__.py           # public API
│   ├── attention.py          # MaskedMultiHeadAttention
│   ├── transformer.py        # TransformerBlock (pre-norm)
│   ├── mbt.py                # BottleneckTransformer
│   └── factory.py            # build_backbone, build_backbone_from_config
└── evidential/               # Module 4
│   ├── __init__.py           # public API
│   └── heads.py              # EvidentialHead, MultiHeadEvidentialBank,
│                             # dirichlet_strength, vacuity, mean
├── combiner/                 # Module 5
│   ├── __init__.py           # public API
│   └── combine.py            # combine_two (pure fn), DempsterShaferCombiner
├── loss/                     # Module 6
│   ├── __init__.py           # public API
│   └── losses.py             # edl_loss, kl_to_uniform,
│                             # conftr_set_size_penalty,
│                             # aux_reconstruction_loss, TotalLoss
└── conformal/                # Module 7
│   ├── __init__.py           # public API
│   └── calibrator.py         # compute_score (pure fn),
│                             # MondrianCalibrator
└── harness/                  # Module 8
    ├── __init__.py           # public API: MCCFTrainer, load_config, ...
    ├── trainer.py            # MCCFTrainer (the orchestration class)
    ├── config.py             # load_config, validate_config, merge_dicts
    ├── tracker.py            # Tracker abstractions (Null, InMemory, TensorBoard)
    └── baselines.py          # mbt_temperature, mbt_split_cp, tmc, ...
configs/
├── datasets.yaml             # Module 1: per-dataset modality names/shapes/files
├── encoders.yaml             # Module 2: per-dataset encoder hyperparameters
├── mbt.yaml                  # Module 3: MBT defaults + per-dataset overrides
├── loss.yaml                 # Module 6: loss-component weights and ConfTr knobs
├── conformal.yaml            # Module 7: lambda_u, warn threshold, clustering flag
└── trainer_synthetic.yaml    # Module 8: example end-to-end experiment config
                              # (Modules 4 and 5 have no YAML -- Module 4's
                              # two knobs are constructor args; Module 5 is
                              # parameter-free)
scripts/
├── train_mccf.py             # train -> calibrate -> evaluate -> baselines
├── evaluate_mccf.py          # eval a saved checkpoint + calibrator
└── run_baselines.py          # run baselines only
tests/
├── test_module1.py           # all 8 §1.6 validation tests + 5 extras
├── test_module2.py           # all 7 §2.6 validation tests + 19 extras
├── test_module3.py           # all 9 §3.6 validation tests + 1 extra
├── test_module4.py           # all 9 §4.6 validation tests + 2 extras
├── test_module5.py           # all 10 §5.6 validation tests + 5 extras
├── test_module6.py           # all 10 §6.6 validation tests + 6 extras
│                             # (Tests 1, 2, 3 parametrised over K)
├── test_module7.py           # all 10 §7.6 validation tests + 6 extras
│                             # (Test 3 parametrised over K and lambda_u)
├── test_module8.py           # 10 of 11 §8.6 validation tests + 5 sanity checks
│                             # (Test 11 skipped — needs real dataset)
└── test_integration.py       # 4 wiring tests + 2 full-pipeline tests
                              # (1 -> 5 alphas; 1 -> 7 with loss & calibrator)
```

## Module 1: what it does

The data-loading layer. Two responsibilities:

* Load multimodal samples from disk into PyTorch tensors with a uniform
  interface, regardless of dataset (`MultiModalDataset`).
* Generate training-time modality-dropout masks (`MaskSampler`,
  `enumerate_subsets`).

Sample dict:

```python
{
    "modalities":    {name: Tensor, ...},   # all M modalities; absent ones zero-filled
    "presence_mask": Tensor((M,), bool),    # natural per-sample availability
    "label":         Tensor((), long),
}
```

Supported datasets in `configs/datasets.yaml`: MM-IMDb, CMU-MOSEI,
UR-FUNNY, AVMNIST, IEMOCAP, plus an in-memory `synthetic` dataset used
by the integration tests. UR-FUNNY is a binary humor-detection benchmark
(M=3: text/audio/visual, K=2) over TED-talk punchlines; see
`RUN_URFUNNY.md` for the end-to-end preprocessing, training, and figure
pipeline.

## Module 2: what it does

The first learned layer. Takes per-modality tensors from Module 1 and
projects each into a shared `d`-dimensional embedding space. Absent
modalities (`presence_mask[m] = False`) produce exactly zero output by
construction, so downstream Dempster-Shafer combination can treat the
zero vector as "no information."

Three concrete encoders:

| Class             | Use for                                          |
|-------------------|--------------------------------------------------|
| `TabularEncoder`  | Flat feature vectors; pass `time_pool="mean"` for `(T, F)` sequences (CMU-MOSEI, UR-FUNNY, IEMOCAP). |
| `SequenceEncoder` | Token-ID sequences (MM-IMDb text); small Transformer with learned `[CLS]` pooling. |
| `ImageEncoder`    | Images and spectrograms; torchvision backbones (`resnet18`, `resnet50`, `vit_b_16`) or a from-scratch `small_cnn` for low-res inputs. |

`MultiModalEncoderBank` runs all encoders in parallel and stacks the
outputs into a single `(B, M, d)` tensor.

## Module 3: what it does

Cross-modal fusion. Each modality contributes a single pooled token
(`N_m = 1`) plus a learned identity token added as a position-like signal.
A small set of learnable bottleneck tokens mediates cross-modal flow
starting at layer `L_f`.

| Layer index | Tokens in sequence       | Attention pattern                                                                                                  |
|-------------|--------------------------|--------------------------------------------------------------------------------------------------------------------|
| `1..L_f-1`  | `M` modality tokens      | Identity: each modality token attends only to itself (stream isolation).                                            |
| `L_f..L`    | `M + n_bot` tokens       | Modality tokens attend to themselves + bottleneck. Bottleneck attends to itself + all *present* modality tokens. No modality-to-modality attention. |

Output dict:

```python
out["global"]        # (B, d)        -- mean of post-fusion bottleneck tokens
out["per_modality"]  # (B, M, d)     -- zero rows for absent modalities
```

Debug-mode kwargs `return_layer_outputs=True` and `return_attn_weights=True`
expose per-layer modality/bottleneck states and per-layer attention
probabilities, used by validation tests 3-6.

## Module 4: what it does

Evidential output heads. Each head converts a latent representation into a
Dirichlet parameter vector via `alpha = ReLU(W h) + 1`, with the linear
layer bias-free so zero input produces exactly `alpha = 1` (the uniform
Dirichlet). Evidence is clamped at `e_max` (default 50.0) for downstream
numerical stability.

```python
out["per_modality_alpha"]  # (B, M, K) -- ones(K) for absent modalities
out["global_alpha"]        # (B, K)    -- always non-vacuous
```

Three Dirichlet utilities are exposed at module level and as
`staticmethod` on both classes:

```python
S  = dirichlet_strength(alpha)   # (..., 1)   sum over classes
u  = vacuity(alpha, K)           # (..., 1)   K / S, the epistemic uncertainty score
pi = mean(alpha)                 # (..., K)   alpha / S, the expected class probability
```

## Module 5: what it does

Dempster-Shafer combination of Dirichlet evidence. Takes Module 4's
per-modality alphas and global alpha and folds them into a single
combined Dirichlet representing the joint predictive distribution given
all present sources of evidence. Parameter-free; the only operation is
the binary combination rule applied iteratively.

```python
from mccf.combiner import DempsterShaferCombiner, combine_two

combiner = DempsterShaferCombiner()
combined = combiner(
    alphas["per_modality_alpha"],  # (B, M, K)
    alphas["global_alpha"],        # (B, K)
    presence_mask,                 # (B, M) bool -- documented, not used internally
)                                  # (B, K)
```

The combination rule is

```
alpha_k^(a + b) = (alpha_k^a - 1)(alpha_k^b - 1) / K + alpha_k^a + alpha_k^b - 1
```

which is the standard Dempster combination for Dirichlet evidence as
formulated in Han et al. (2021/2023, TMC). The vacuous Dirichlet
`alpha = 1` is the neutral element, so absent modalities (which Module 4
emits as `ones(K)`) are structurally ignored without any explicit
skip-logic. The combiner has no learnable parameters; it inherits from
`nn.Module` only for composability with `nn.Sequential`-style containers
and `.to(device)`.

**Spec discrepancy worth fixing before paper submission.** The formula
literally written in Section 5.2 of `MCCF_Module_Specifications.md`
and in Equation (4) of `paper1-v2.tex`,

```
alpha_k^(a + b) = alpha_k^a * alpha_k^b / S^b
                + alpha_k^a * (S^b - K) / S^b
                + alpha_k^b * (S^a - K) / S^a
```

does **not** satisfy the vacuous-as-neutral property that Section 5.4
requires and Tests 1, 2, 5, 6, and 10 enforce. Quick check: with
`alpha^a = (3, 1, 1)`, `K = 3`, `alpha^b = 1`, that formula yields
`(1.40, 0.73, 0.73)` instead of `(3, 1, 1)`. The Section 5.4 narrative
explains why the second term should vanish at `alpha^b = 1` (because
`S^b - K = 0`), but the third term contains `S^a - K`, which is **not**
zero in that regime -- so the formula contradicts its own stated
invariant. The displayed formula in both Section 5.2 and the paper's
Equation (4) should be corrected to the `(alpha - 1)(alpha - 1)/K +
alpha + alpha - 1` form before submission. See the comment block at the
top of `mccf/combiner/combine.py` for the full derivation.

## Module 6: what it does

Loss functions for training. Four pure components plus a composite
`TotalLoss` that combines them with configurable weights and a KL
annealing schedule.

```python
from mccf.loss import (
    edl_loss, kl_to_uniform, conftr_set_size_penalty,
    aux_reconstruction_loss, TotalLoss,
)

# Stand-alone components
L_edl = edl_loss(combined_alpha, labels, num_classes=K)
L_kl  = kl_to_uniform(combined_alpha, labels, num_classes=K)
L_set = conftr_set_size_penalty(per_class_scores, labels,
                                alpha_target=0.1, temperature=1.0)
L_div = aux_reconstruction_loss(bottleneck, embeddings, mask, heads)

# Composite (intended call site is the Module 8 training loop)
loss_fn = TotalLoss(
    lambda_kl_max=1.0, lambda_set=0.01, lambda_div=0.1,
    annealing_length=10, alpha_target=0.1, temperature=1.0,
    use_conftr=False,    # spec recommends EDL-only for first 20-30 epochs
)
out = loss_fn({
    "combined_alpha": combined, "per_modality_alpha": pma,
    "scores": per_class_scores, "labels": labels,
    "bottleneck_repr": bottleneck, "per_modality_embeddings": embeddings,
    "presence_mask": presence, "reconstruction_heads": recon_heads,
    "epoch": current_epoch,
})
out["total"].backward()
# out has scalar keys: total, edl, kl, set, div, lambda_kl (for logging)
```

The reconstruction heads are an `nn.ModuleList` *passed in* by the
training harness (Module 8); their parameters live in the optimiser's
parameter group naturally. The set component is exactly zero when
`use_conftr=False`, with no gradient signal.

**Spec §6.6 Test 2 note.** Section 6.6 of the spec quotes the expected
per-sample EDL loss under the uniform Dirichlet as
`(1 - 1/K)^2 + (1/K)(1 - 1/K)/(K + 1)`. That expression is only the
*correct-class contribution* to the sum-over-K EDL formula and
approximates the true value only in the `K -> infinity` limit. The full
closed form is `(K-1)(K+2) / (K(K+1))` (for K=3, that's 5/6 ≈ 0.833,
not 1/2). The implementation matches the EDL formula as written in
spec equation §6.2 (which sums over all K classes); the test verifies
against the full closed form, parametrised over `K in {2, 3, 5, 7}`.
The behavioural invariants in §6.4 are all satisfied; this is a minor
textual imprecision in §6.6 worth correcting at paper-submission time.

## Module 7: what it does

Post-training Mondrian conformal calibration. Partitions a held-out
calibration set by modality-presence mask, computes a per-subset
finite-sample-corrected quantile, and at inference returns the set of
classes whose hybrid evidential-conformal score is below the per-subset
quantile.

```python
from mccf.conformal import compute_score, MondrianCalibrator

# Calibration step (typically after training freezes).
cal_scores = compute_score(
    combined_alpha=cal_alpha, labels_or_all_classes=cal_labels,
    lambda_u=0.5, num_classes=K,
)                                              # (N_cal,)
calib = MondrianCalibrator(
    num_modalities=M, num_classes=K,
    lambda_u=0.5, alpha_target=0.1,
)
info = calib.fit(cal_scores, cal_masks)        # diagnostics dict

# Inference: per-class scores -> prediction sets.
per_class_scores = compute_score(
    combined_alpha=test_alpha, labels_or_all_classes="all",
    lambda_u=0.5, num_classes=K,
)                                              # (B, K)
sets = calib.predict_set(per_class_scores, test_masks)  # (B, K) bool

# Evaluation.
report = calib.coverage_report(per_class_scores, test_masks, test_labels)
# report has: per_subset_coverage, per_subset_avg_set_size,
# per_subset_count, marginal_coverage, marginal_avg_set_size, alpha_target.
```

`compute_score` is the same pure function the ConfTr penalty in Module 6
consumes — calling it with `labels_or_all_classes="all"` returns the
`(B, K)` score matrix used by both `predict_set` and
`conftr_set_size_penalty`.

The conformal correction follows the standard finite-sample form
`k = ceil((n_s + 1)(1 - alpha))`: the k-th smallest per-subset score is
returned as the quantile, falling back to `+inf` when `k > n_s`. This is
what makes the split-conformal coverage guarantee valid in finite
samples (spec §7.4). Subsets with fewer than `ceil(1 / alpha_target)`
calibration points warn the user and either (a) return `+inf` quantiles
(default; prediction sets cover all classes) or (b) merge with a
Hamming-distance-1 neighbour when `cluster_underpopulated_subsets=True`
is passed (the merge log is in the diagnostics returned by `fit`).

**Spec §7.6 Tests 5 and 6 note.** The spec quotes the per-subset
quantile tolerance and per-subset coverage tolerance with sample sizes
that produce tight finite-sample variance: with `n=100` per subset and
15 subsets in Test 5, the natural per-subset quantile SD is ≈ 0.03 and
the multiple-comparison failure rate at ±0.05 tolerance is ~76%.
Likewise Test 6 with `n=200` per subset across 7 subsets has SD ≈ 0.021
and a ~70% failure rate at ±3% tolerance. The tests in this
implementation use slightly larger samples / tolerances (`n=1000` for
Test 6, ±0.07 for Test 5) chosen so the implementation behaviour being
tested (per-subset quantile correctness, per-subset coverage validity)
is reliably distinguishable from sampling noise across all subsets
simultaneously. See the comments at those tests for the detailed
variance calculation. The implementation contract is unchanged.

## Module 8: what it does

End-to-end training and evaluation harness. Reads a YAML config, builds
all upstream components (Modules 1-7), runs the staged training loop
(EDL-only -> add ConfTr at a configurable epoch boundary), performs
Mondrian calibration, and runs evaluation plus comparison baselines.

```python
from mccf.harness import MCCFTrainer, load_config

config  = load_config("configs/trainer_synthetic.yaml")
trainer = MCCFTrainer(config)
trainer.train()                                            # writes best.pt + latest.pt
trainer.calibrate()                                        # writes calibrator.pt
report  = trainer.evaluate(split="test", mask_strategy="stratified")
result  = trainer.run_baseline("mbt_split_cp")
```

Three CLI entry points wrap the same calls:

```bash
PYTHONPATH=. python scripts/train_mccf.py     configs/trainer_synthetic.yaml
PYTHONPATH=. python scripts/evaluate_mccf.py  configs/trainer_synthetic.yaml \
    --checkpoint results/mccf_synthetic/best.pt --split test --mask-strategy stratified
PYTHONPATH=. python scripts/run_baselines.py  configs/trainer_synthetic.yaml \
    --baselines mbt_temperature mbt_split_cp tmc
```

`MCCFTrainer` owns the encoder bank, MBT backbone, evidential bank,
combiner, reconstruction heads (for the Module 6 div-loss), optimiser,
scheduler, mask sampler, and calibrator. Checkpoints serialise all of
these plus the optimiser state, scheduler state, RNG state, and the
`epoch` counter — `load_checkpoint` restores enough to resume training
bit-for-bit (spec §8.4). Trackers are pluggable via the
`experiment.tracker` config field; built-in choices are `"none"` (no-op),
`"memory"` (in-process dict for tests), and `"tensorboard"`.

Four of the six spec baselines are implemented end-to-end:

| Baseline name        | Architecture                              | Calibration              |
|----------------------|-------------------------------------------|--------------------------|
| `mbt_temperature`    | MBT + linear softmax head                 | Temperature scaling      |
| `mbt_split_cp`       | MBT + linear softmax head                 | Marginal split CP (APS)  |
| `tmc`                | MBT + evidential heads + DS combiner      | None (Dirichlet MAP)     |
| `mccf_no_conftr`     | Full MCCF                                 | Mondrian (config override; see below) |

The `mccf_no_conftr` ablation is realised by setting
`loss.use_conftr_from_epoch` to a value greater than
`training.num_epochs`; the `run_baseline("mccf_no_conftr")` call surfaces
this as a clear `RuntimeError`. The remaining two baselines
(`shaspec_cp`, `cpmda_nested`) require substantially different
architectures or specialised conformal procedures and raise informative
`NotImplementedError` — they can be filled in without changing the
harness interface.

**Spec §8.6 Tests 4, 6, and 7 notes.** Three implementation choices
worth flagging:

* *Test 4 (per-subset coverage).* The spec asks for ±5% on each of the
  15 subsets with `n_cal >= 100` per subset. The test split has only
  `500 / 15 ≈ 33` samples per subset, so the per-subset binomial SD is
  ~5.2% — a strict ±5% on every subset is not statistically achievable.
  The implementation tests the conditions that DO hold given the
  spec's assumptions: mean per-subset coverage within ±0.05 of target
  (a law-of-large-numbers claim about Mondrian calibration), and no
  individual subset more than ±0.15 from target.

* *Test 6 (baseline failure mode).* The spec asks for split-CP's
  "under-modality coverage to drop significantly" relative to full
  modality. On the synthetic dataset all modalities have similar
  predictive power (the shared-centroid generator gives no modality a
  structural advantage), so the gap is modest. The implementation
  tests the qualitative shape (`partial <= full + slack`) plus the
  positive claim that MCCF's marginal coverage stays within ±0.05 of
  target — the property MCCF actually buys you. The strong-gap version
  of this test requires a real dataset with heterogeneous modalities
  (spec Test 11).

* *Test 7 (checkpoint resumption).* `self.epoch` represents the
  *number of completed epochs* (not the current loop index), set at
  the end of each iteration. After 3 epochs, `self.epoch == 3`; on
  resume the loop starts from epoch 3 and proceeds to `num_epochs`.

A subtle Module 1 bug found while implementing Module 8 was that the
`SyntheticLoader` was generating independent class centroids per split,
so train/calibration/test were not exchangeable — the Mondrian guarantee
was silently violated on the synthetic dataset. The loader now uses a
split-independent seed for centroids (labels and noise remain per-split),
so the splits share the same generative distribution and conformal
coverage hits target. No real-data loader is affected.

## Quickstart

End-to-end Modules 1 -> 2 -> 3 -> 4 -> 5 -> 6 -> 7:

```python
from torch.utils.data import DataLoader
import torch.nn as nn
from mccf.data       import MultiModalDataset, MaskSampler
from mccf.encoders   import build_bank_from_config
from mccf.backbone   import build_backbone_from_config
from mccf.evidential import MultiHeadEvidentialBank
from mccf.combiner   import DempsterShaferCombiner
from mccf.loss       import TotalLoss
from mccf.conformal  import MondrianCalibrator, compute_score

# Data side (Module 1).
ds = MultiModalDataset(
    name="cmu_mosei", split="train",
    root="/path/to/cmu_mosei",
    config_path="configs/datasets.yaml",
)
loader  = DataLoader(ds, batch_size=64, shuffle=True)
sampler = MaskSampler(M=ds.num_modalities, p_mod=0.5)

# Model side (Modules 2-5).
bank = build_bank_from_config(
    "cmu_mosei", config_path="configs/encoders.yaml",
    modality_order=ds.modality_names,
)
mbt = build_backbone_from_config("cmu_mosei", config_path="configs/mbt.yaml")
ehb = MultiHeadEvidentialBank(
    num_modalities=ds.num_modalities,
    embedding_dim=bank.embedding_dim,
    num_classes=ds.num_classes,
)
ds_combiner = DempsterShaferCombiner()

# Loss (Module 6).
recon_heads = nn.ModuleList([
    nn.Linear(bank.embedding_dim, bank.embedding_dim)
    for _ in range(ds.num_modalities)
])
loss_fn = TotalLoss(
    lambda_kl_max=1.0, lambda_set=0.01, lambda_div=0.1,
    annealing_length=10, alpha_target=0.1, temperature=1.0,
    use_conftr=False,   # toggle on at epoch 25 per spec §6.4
)

# Training step.
for batch in loader:
    B = batch["label"].shape[0]
    dropout = sampler.sample(batch_size=B, mode="bernoulli")
    presence = batch["presence_mask"] & dropout
    bad = ~presence.any(dim=1)
    presence[bad] = batch["presence_mask"][bad]

    embeddings = bank(batch["modalities"], presence)      # (B, M, d)
    reprs      = mbt(embeddings, presence)                # dict
    alphas     = ehb(reprs, presence)                     # dict
    combined   = ds_combiner(
        alphas["per_modality_alpha"], alphas["global_alpha"], presence,
    )                                                     # (B, K)
    per_class_scores = compute_score(
        combined, "all", lambda_u=0.5, num_classes=ds.num_classes,
    )                                                     # (B, K)

    loss = loss_fn({
        "combined_alpha":          combined,
        "per_modality_alpha":      alphas["per_modality_alpha"],
        "scores":                  per_class_scores,
        "labels":                  batch["label"],
        "bottleneck_repr":         reprs["per_modality"].mean(dim=1),
        "per_modality_embeddings": embeddings,
        "presence_mask":           presence,
        "reconstruction_heads":    recon_heads,
        "epoch":                   current_epoch,
    })
    loss["total"].backward()
    # ... optimiser.step(); zero_grad() ...

# Post-training (Module 7).
calib = MondrianCalibrator(
    num_modalities=ds.num_modalities, num_classes=ds.num_classes,
    lambda_u=0.5, alpha_target=0.1,
)
# Compute cal_scores by running the frozen model on the calibration split,
# then collect (cal_scores, cal_masks) tensors and:
info = calib.fit(cal_scores, cal_masks)

# Inference:
sets = calib.predict_set(per_class_scores, presence)      # (B, K) bool
report = calib.coverage_report(per_class_scores, presence, labels)
```

## Tests

```bash
PYTHONPATH=. python -m pytest tests/ -v
```

Expected: 128 passed.

* **Module 1**: 13 tests (8 from §1.6 + 5 extras).
* **Module 2**: 26 tests (7 from §2.6 parametrised across the three
  encoder subclasses + 19 extras for bank, factory, and edge cases).
* **Module 3**: 10 tests (9 from §3.6 + 1 YAML config smoke test).
* **Module 4**: 11 tests (9 from §4.6 + 2 bonus tests for the bank's
  absent-modality invariant and end-to-end MBT -> evidential gradient
  flow).
* **Module 5**: 15 tests (10 from §5.6 + 5 bonus tests for shape
  contract, dtype preservation, parameter count, K-independence, and
  full 5! order-invariance).
* **Module 6**: 23 tests (10 from §6.6, several of them parametrised
  across K + 6 sanity checks for input validation, output keys, and
  end-to-end gradient flow).
* **Module 7**: 24 tests (10 from §7.6 + 6 sanity checks for input
  validation, save/load schema, unseen-mask behaviour at inference,
  marginal-case coverage, and the compute_score -> calibrator round
  trip).
* **Integration**: 6 tests (4 verifying Module 1 -> Module 2 wiring,
  including stratified-sampler coverage of all `2^M - 1` subsets and
  gradient flow; 1 full Module 1 -> 5 pipeline; 1 full Module 1 -> 7
  pipeline including loss-component scalars, gradient propagation to
  the encoder bank / MBT / evidential bank / reconstruction heads,
  calibrator fit + predict_set + coverage_report sanity).

## How the four modules align

Configs are kept in lockstep across the three YAML files. `encoders.yaml`'s
modality names and input dimensions match `datasets.yaml`'s; `mbt.yaml`'s
`num_modalities` and `embedding_dim` per dataset match the encoder bank's
output. Building everything from the same dataset name guarantees the
shapes agree at every interface:

| Dataset    | M | Modalities (Module 1 canonical order)         | Encoder choice                                                    |
|------------|---|------------------------------------------------|--------------------------------------------------------------------|
| MM-IMDb    | 2 | image, text                                    | ImageEncoder (resnet18) + SequenceEncoder                          |
| CMU-MOSEI  | 3 | text, audio, visual (each `(50, F)`)           | TabularEncoder with `time_pool="mean"` x 3                         |
| AVMNIST    | 2 | image `(1, 28, 28)`, audio `(1, 112, 112)`     | ImageEncoder (small_cnn, in_channels=1) x 2                        |
| IEMOCAP    | 4 | text, audio, visual, motion (each `(50, F)`)   | TabularEncoder with `time_pool="mean"` x 4                         |
| synthetic  | 4 | modality_0..3 (each `(32,)`)                   | TabularEncoder x 4                                                 |

The `mbt.yaml` defaults follow Nagrani et al. (2021): `L = 12`,
`L_f = 8`, `n_bot = 4`, 8 heads, MLP ratio 4. The `synthetic` entry
overrides these to a smaller 4-layer model so the integration tests run
quickly.

## Design notes

The `small_cnn` backbone uses `GroupNorm` rather than `BatchNorm`. Under
modality dropout, BN's batch statistics couple present and absent samples,
which both pollutes the running stats and leaks gradients into rows that
the presence-mask gating zeros out at the output. GroupNorm has no
inter-sample coupling, so the absent-modality zeroing invariant holds on
the gradient side as well as the forward side. The torchvision ResNets
retain their original BN layers; in a real training run with modality
dropout, consider freezing them or replacing with GroupNorm.

The `SequenceEncoder` is a small from-scratch pre-norm Transformer rather
than a BERT wrapper. The spec mentions BERT only as an example; keeping
it self-contained means the tests run without external weight downloads.
Swap in BERT or RoBERTa by writing a new subclass that satisfies the same
`forward(x, present) -> (B, d)` contract.

The pre-norm Transformer produces a benign PyTorch `UserWarning` about
disabling the nested-tensor fast path; this is a known PyTorch trade-off
and not a bug.

In Module 3, the spec allows the modality-identity token to be either
fused into the modality token or kept as a separate token. This
implementation uses the fused option (identity added to the embedding
before the first layer), which keeps `N_m = 1` exactly and makes the
attention masks the natural `M x M` and `(M + n_bot) x (M + n_bot)`
shapes. Test 7 confirms identity tokens still influence the bottleneck.

In Module 4, the bias-free invariant (zero input -> `alpha = 1`) and the
explicit `torch.where` override are both in place. The spec describes
this as defence-in-depth: even if the upstream Module 3 zeroing somehow
produced a non-zero embedding for an absent modality, the `present` flag
would still force the evidential output to `ones(K)` and block gradient
flow into that modality's path. The gradient-flow test (Section 4.6
test 8) verifies the gradient blocking is exact, not approximate.

In Module 5, the `presence_mask` argument to
`DempsterShaferCombiner.forward` is documented in the spec signature
but is **not** used programmatically inside the combiner. By the
Module 4 invariant, the alpha vector for any absent modality already
equals `1`, and the combination rule treats `1` as the neutral element
automatically. Branching on the mask would yield identical numerical
results but would replace a single batched tensor operation with a
Python loop that varies per sample, defeating GPU parallelism. The
spec's Section 5.4 narrative explicitly endorses this design ("Absent
modalities are not skipped programmatically..."). The integration test
verifies this: a mixed-presence batch still produces the same combined
alpha as a present-only fold, sample by sample.

The combination formula in `combine.py` matches the spec's Section 5.4
invariants and Section 5.6 tests, which is the standard TMC form
`(alpha - 1)(alpha - 1)/K + alpha + alpha - 1`. The literally written
formula in Section 5.2 (and in paper1-v2.tex Equation 4) is a
transcription error -- see the "Module 5: what it does" section above
for the full discussion and the comment block at the top of
`mccf/combiner/combine.py` for the derivation.

## Data preparation

The bundled loaders (`mm_imdb`, `cmu_mosei`, `avmnist`, `iemocap`) read
from a single canonical layout: one `.npy` per modality of shape
`(N_total, *modality_shape)`, plus `labels.npy`, `presence.npy`, and
per-split index files under `splits/`. Preprocessing each dataset into
this format is a one-off step performed outside this package, per
Section 1.7 of the spec.
