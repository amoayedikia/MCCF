"""Integration tests: Module 1 (data) wired into Module 2 (encoders).

Verifies that:
* The dict shape produced by ``MultiModalDataset`` / a ``DataLoader`` is
  exactly what ``MultiModalEncoderBank`` consumes.
* The canonical modality order from Module 1 matches the encoder bank's
  output ``M``-axis when ``modality_order`` is passed.
* Training-time modality dropout (``MaskSampler``) AND-combined with the
  dataset's natural presence mask produces zero-row-free presence
  matrices that the bank handles correctly.
* The bank's absent-modality zeroing invariant holds in the integrated
  pipeline (not only in isolation).
"""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from mccf.data import MaskSampler, MultiModalDataset
from mccf.encoders import build_bank_from_config


def _synth_loader(split: str, batch_size: int = 8) -> DataLoader:
    ds = MultiModalDataset(
        name="synthetic", split=split, root="",
        config_path="configs/datasets.yaml",
    )
    # Trivial collate: stack tensors per modality, stack presence, stack labels.
    def collate(items):
        modalities = {
            name: torch.stack([it["modalities"][name] for it in items], dim=0)
            for name in items[0]["modalities"]
        }
        presence_mask = torch.stack([it["presence_mask"] for it in items], dim=0)
        labels = torch.stack([it["label"] for it in items], dim=0)
        return {"modalities": modalities, "presence_mask": presence_mask, "label": labels}
    return DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate)


def test_integration_synthetic_one_batch() -> None:
    """A single train batch flows from dataset to encoder bank without errors."""
    ds = MultiModalDataset(
        name="synthetic", split="train", root="",
        config_path="configs/datasets.yaml",
    )
    bank = build_bank_from_config(
        "synthetic",
        config_path="configs/encoders.yaml",
        modality_order=ds.modality_names,
    )
    bank.eval()

    loader = _synth_loader("train", batch_size=16)
    batch = next(iter(loader))

    # Shape contract: bank consumes the collated dict and presence mask.
    embeddings = bank(batch["modalities"], batch["presence_mask"])
    assert embeddings.shape == (16, ds.num_modalities, bank.embedding_dim)

    # Bank's modality axis is in the canonical dataset order.
    assert bank.modality_names == tuple(ds.modality_names)


def test_integration_mask_sampler_with_natural_presence() -> None:
    """Combining MaskSampler dropout with the dataset's presence mask yields
    a valid bank input where absent rows are zeroed."""
    ds = MultiModalDataset(
        name="synthetic", split="train", root="",
        config_path="configs/datasets.yaml",
    )
    bank = build_bank_from_config(
        "synthetic",
        config_path="configs/encoders.yaml",
        modality_order=ds.modality_names,
    )
    bank.eval()

    sampler = MaskSampler(M=ds.num_modalities, p_mod=0.5)
    loader = _synth_loader("train", batch_size=32)
    batch = next(iter(loader))

    B = batch["label"].shape[0]
    dropout_mask = sampler.sample(batch_size=B, mode="bernoulli")
    presence = batch["presence_mask"] & dropout_mask
    # The AND can in principle produce all-zero rows; force at least one
    # modality present per row to mirror what the training harness would do.
    bad = ~presence.any(dim=1)
    if bad.any():
        # Re-enable the natural-presence-set modality for those rows.
        presence[bad] = batch["presence_mask"][bad]

    embeddings = bank(batch["modalities"], presence)
    assert embeddings.shape == (B, ds.num_modalities, bank.embedding_dim)

    # Absent rows are exactly zero in the bank output.
    absent = ~presence  # (B, M)
    for m in range(ds.num_modalities):
        if absent[:, m].any():
            assert torch.all(embeddings[absent[:, m], m, :] == 0)


def test_integration_calibration_split_with_stratified_sampler() -> None:
    """The calibration split is large enough that a stratified mask sampler
    covers all 2^M - 1 = 15 non-empty subsets, and the encoder bank
    correctly handles every subset including singletons."""
    ds = MultiModalDataset(
        name="synthetic", split="calibration", root="",
        config_path="configs/datasets.yaml",
    )
    M = ds.num_modalities
    assert M == 4  # synthetic config
    bank = build_bank_from_config(
        "synthetic",
        config_path="configs/encoders.yaml",
        modality_order=ds.modality_names,
    )
    bank.eval()

    # 15 subsets x 8 samples = 120 calibration samples; fits in the
    # synthetic config's calibration split (1500).
    sampler = MaskSampler(M=M, p_mod=0.5)
    presence = sampler.sample(batch_size=15 * 8, mode="stratified")
    # Each non-empty subset appears exactly 8 times.
    subset_ints = (
        presence.int() * torch.tensor([1 << j for j in range(M)])
    ).sum(dim=1)
    unique, counts = torch.unique(subset_ints, return_counts=True)
    assert unique.numel() == 15
    assert (counts == 8).all()

    # Get the first 120 calibration samples and run them through the bank.
    loader = _synth_loader("calibration", batch_size=120)
    batch = next(iter(loader))
    embeddings = bank(batch["modalities"], presence)
    assert embeddings.shape == (120, M, bank.embedding_dim)
    # Singleton-modality rows have exactly one non-zero embedding slice.
    singleton_rows = presence.sum(dim=1) == 1
    if singleton_rows.any():
        nonzero_per_row = (embeddings[singleton_rows].abs().sum(dim=-1) > 0).sum(dim=1)
        assert (nonzero_per_row == 1).all()


def test_integration_gradient_flow_through_full_pipeline() -> None:
    """Loss.backward() through the full pipeline produces non-NaN gradients
    on bank parameters."""
    ds = MultiModalDataset(
        name="synthetic", split="train", root="",
        config_path="configs/datasets.yaml",
    )
    bank = build_bank_from_config(
        "synthetic",
        config_path="configs/encoders.yaml",
        modality_order=ds.modality_names,
    )
    bank.train()

    loader = _synth_loader("train", batch_size=8)
    batch = next(iter(loader))

    sampler = MaskSampler(M=ds.num_modalities, p_mod=0.3)
    presence = (
        batch["presence_mask"]
        & sampler.sample(batch_size=batch["label"].shape[0], mode="bernoulli")
    )
    bad = ~presence.any(dim=1)
    presence[bad] = batch["presence_mask"][bad]

    embeddings = bank(batch["modalities"], presence)
    loss = embeddings.sum()
    loss.backward()

    nonzero = sum(
        1 for p in bank.parameters()
        if p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    )
    assert nonzero > 0, "expected at least one bank parameter to receive a gradient"


# ---------------------------------------------------------------------------
# Module 5 wiring: full Module 1 -> 2 -> 3 -> 4 -> 5 pipeline
# ---------------------------------------------------------------------------
def test_integration_full_pipeline_through_combiner() -> None:
    """End-to-end test that the encoder bank's output flows through the MBT
    backbone, the evidential bank, and finally the Dempster-Shafer combiner
    to produce a single combined Dirichlet of shape (B, K).

    Verifies four contracts at the Module 4 -> 5 interface:

    1. The dict the evidential bank emits has exactly the keys the combiner
       expects (``per_modality_alpha``, ``global_alpha``), and the shapes
       match (B, M, K) and (B, K).
    2. The combiner output is a valid Dirichlet (all entries strictly
       positive, no inf/NaN) on real upstream evidence.
    3. The absent-modality invariant survives the full pipeline: rows
       where the encoder bank zeroed an embedding produce a per-modality
       alpha of exactly 1, which the combiner treats as the neutral
       element. Combining a present-modality-only fold against the full
       fold gives the same answer.
    4. Gradients flow all the way back from the combined alpha to the
       encoder-bank parameters, with no NaNs along the way.
    """
    from mccf.backbone   import build_backbone_from_config
    from mccf.combiner   import DempsterShaferCombiner, combine_two
    from mccf.evidential import MultiHeadEvidentialBank

    ds = MultiModalDataset(
        name="synthetic", split="train", root="",
        config_path="configs/datasets.yaml",
    )
    M, K = ds.num_modalities, ds.num_classes
    assert M == 4 and K >= 2

    bank = build_bank_from_config(
        "synthetic",
        config_path="configs/encoders.yaml",
        modality_order=ds.modality_names,
    )
    mbt = build_backbone_from_config("synthetic", config_path="configs/mbt.yaml")
    ehb = MultiHeadEvidentialBank(
        num_modalities=M, embedding_dim=bank.embedding_dim, num_classes=K,
    )
    combiner = DempsterShaferCombiner()

    bank.train(); mbt.train(); ehb.train()  # for gradient check

    # Use a deliberately patchy presence mask so the absent-modality path
    # is exercised, but at least one modality is present per row.
    loader = _synth_loader("train", batch_size=8)
    batch = next(iter(loader))
    B_size = batch["label"].shape[0]

    sampler = MaskSampler(M=M, p_mod=0.5)
    presence = batch["presence_mask"] & sampler.sample(batch_size=B_size, mode="bernoulli")
    bad = ~presence.any(dim=1)
    if bad.any():
        presence[bad] = batch["presence_mask"][bad]

    # Forward through Modules 2 -> 3 -> 4 -> 5.
    embeddings = bank(batch["modalities"], presence)              # (B, M, d)
    reprs      = mbt(embeddings, presence)                        # dict
    alphas     = ehb(reprs, presence)                             # dict
    combined   = combiner(
        alphas["per_modality_alpha"], alphas["global_alpha"], presence,
    )                                                              # (B, K)

    # --- Contract 1: shapes ------------------------------------------------
    assert alphas["per_modality_alpha"].shape == (B_size, M, K)
    assert alphas["global_alpha"].shape == (B_size, K)
    assert combined.shape == (B_size, K)

    # --- Contract 2: combined alpha is a valid Dirichlet ------------------
    assert torch.isfinite(combined).all()
    assert (combined > 0).all()
    # Each input alpha is >= 1, so the combined value should be >= 1 too.
    assert (combined >= 1.0 - 1e-5).all()

    # --- Contract 3: absent-modality invariant survives the pipeline ------
    # For any row that has at least one absent modality, the corresponding
    # per-modality alphas must be exactly 1 (Module 4 invariant) and the
    # full fold must equal the present-only fold.
    pma = alphas["per_modality_alpha"]
    ga  = alphas["global_alpha"]
    expected = torch.empty_like(ga)
    for n in range(B_size):
        # Module 4 invariant: absent rows are ones(K).
        for m_idx in range(M):
            if not presence[n, m_idx]:
                assert torch.allclose(
                    pma[n, m_idx], torch.ones(K), atol=1e-6,
                ), (
                    f"Module 4 invariant violated at sample {n}, modality "
                    f"{m_idx}: alpha = {pma[n, m_idx].tolist()}"
                )
        # Present-only fold.
        acc = ga[n]
        for m_idx in range(M):
            if presence[n, m_idx]:
                acc = combine_two(acc, pma[n, m_idx])
        expected[n] = acc
    assert torch.allclose(combined, expected, rtol=1e-5, atol=1e-6), (
        f"Combiner not equivalent to present-only fold; max abs diff = "
        f"{(combined - expected).abs().max().item():.3e}"
    )

    # --- Contract 4: gradient flow ----------------------------------------
    loss = combined.log().sum()
    loss.backward()

    # At least one parameter in each downstream module receives a finite,
    # non-zero gradient.
    def _has_finite_grad(module):
        for p in module.parameters():
            if (
                p.grad is not None
                and torch.isfinite(p.grad).all()
                and p.grad.abs().sum().item() > 0
            ):
                return True
        return False

    assert _has_finite_grad(bank), "no gradient reached the encoder bank"
    assert _has_finite_grad(mbt),  "no gradient reached the MBT backbone"
    assert _has_finite_grad(ehb),  "no gradient reached the evidential bank"

# ---------------------------------------------------------------------------
# Module 6 + 7 wiring: full Module 1 -> 2 -> 3 -> 4 -> 5 -> 6 -> 7 pipeline
# ---------------------------------------------------------------------------
def test_integration_full_pipeline_through_loss_and_calibrator() -> None:
    """End-to-end test that the full forward pass produces a scalar loss
    (Module 6) and a fitted calibrator with sensible coverage (Module 7).

    The test exercises six interface contracts in one pass:

    1. Module 5's combined alpha is consumed by ``compute_score``
       (Module 7's pure function) to produce per-sample and per-class
       non-conformity scores with the expected shapes.
    2. ``MondrianCalibrator.fit`` accepts per-sample scores and the
       same presence mask used upstream by Modules 1-3.
    3. The fitted calibrator produces prediction sets of the right
       shape and dtype on a held-out sample.
    4. The ``TotalLoss`` (Module 6) consumes the dict produced by
       Modules 3-5 (per-modality alphas, combined alpha, bottleneck
       repr, per-modality embeddings) plus the per-class scores from
       Module 7, and produces a scalar total + the four component
       logging tensors.
    5. ``loss['total'].backward()`` propagates non-NaN gradients to
       the encoder-bank, MBT, and evidential-bank parameters.
    6. ``coverage_report`` returns per-subset and marginal stats with
       sensible numeric ranges.

    Two separate batches are used: one for training-style forward+backward
    through the model and loss, one for calibrator fit+predict to keep
    the moving parts orthogonal and the assertions targeted.
    """
    from mccf.backbone   import build_backbone_from_config
    from mccf.combiner   import DempsterShaferCombiner
    from mccf.conformal  import MondrianCalibrator, compute_score
    from mccf.evidential import MultiHeadEvidentialBank
    from mccf.loss       import TotalLoss

    import torch.nn as nn

    ds = MultiModalDataset(
        name="synthetic", split="train", root="",
        config_path="configs/datasets.yaml",
    )
    M, K = ds.num_modalities, ds.num_classes

    bank = build_bank_from_config(
        "synthetic", config_path="configs/encoders.yaml",
        modality_order=ds.modality_names,
    )
    d = bank.embedding_dim
    mbt = build_backbone_from_config("synthetic", config_path="configs/mbt.yaml")
    ehb = MultiHeadEvidentialBank(num_modalities=M, embedding_dim=d, num_classes=K)
    combiner = DempsterShaferCombiner()
    recon_heads = nn.ModuleList([nn.Linear(d, d) for _ in range(M)])

    bank.train(); mbt.train(); ehb.train()

    # ---- Contract 1, 4, 5: forward + backward through Modules 1..6 ----
    loader_train = _synth_loader("train", batch_size=8)
    batch_train = next(iter(loader_train))
    B_size = batch_train["label"].shape[0]

    sampler = MaskSampler(M=M, p_mod=0.5)
    presence = batch_train["presence_mask"] & sampler.sample(
        batch_size=B_size, mode="bernoulli"
    )
    bad = ~presence.any(dim=1)
    if bad.any():
        presence[bad] = batch_train["presence_mask"][bad]

    embeddings = bank(batch_train["modalities"], presence)
    reprs = mbt(embeddings, presence)
    alphas = ehb(reprs, presence)
    combined = combiner(
        alphas["per_modality_alpha"], alphas["global_alpha"], presence,
    )

    # Compute per-class scores for ConfTr (Module 7 -> Module 6).
    per_class_scores = compute_score(
        combined, "all", lambda_u=0.5, num_classes=K,
    )
    assert per_class_scores.shape == (B_size, K)

    loss_fn = TotalLoss(
        lambda_kl_max=1.0, lambda_set=0.01, lambda_div=0.1,
        annealing_length=10, alpha_target=0.1, temperature=1.0,
        use_conftr=True,
    )
    # The bottleneck repr should match the dim contract; we synthesise it
    # from the MBT output (mean across the modality axis on the post-fusion
    # per-modality reprs is a reasonable proxy).
    bottleneck_repr = reprs["per_modality"].mean(dim=1)  # (B, d)

    out = loss_fn({
        "combined_alpha":          combined,
        "per_modality_alpha":      alphas["per_modality_alpha"],
        "scores":                  per_class_scores,
        "labels":                  batch_train["label"],
        "bottleneck_repr":         bottleneck_repr,
        "per_modality_embeddings": embeddings,
        "presence_mask":           presence,
        "reconstruction_heads":    recon_heads,
        "epoch":                   5,
    })
    assert set(out.keys()) == {"total", "edl", "kl", "set", "div", "lambda_kl"}
    assert torch.isfinite(out["total"]).all()

    out["total"].backward()

    def _has_finite_grad(module):
        for p in module.parameters():
            if (
                p.grad is not None
                and torch.isfinite(p.grad).all()
                and p.grad.abs().sum().item() > 0
            ):
                return True
        return False

    assert _has_finite_grad(bank), "no gradient reached the encoder bank"
    assert _has_finite_grad(mbt),  "no gradient reached the MBT backbone"
    assert _has_finite_grad(ehb),  "no gradient reached the evidential bank"
    assert _has_finite_grad(recon_heads), "no gradient reached the reconstruction heads"

    # ---- Contract 2, 3, 6: fit calibrator and evaluate ----
    bank.eval(); mbt.eval(); ehb.eval()
    loader_cal = _synth_loader("calibration", batch_size=240)
    batch_cal = next(iter(loader_cal))
    B_cal = batch_cal["label"].shape[0]

    # Use stratified masks so all 15 subsets are represented.
    n_per = max(1, B_cal // (2 ** M - 1))
    presence_cal = sampler.sample(batch_size=(2 ** M - 1) * n_per, mode="stratified")
    # Truncate or pad to match B_cal.
    if presence_cal.shape[0] >= B_cal:
        presence_cal = presence_cal[:B_cal]
    else:
        extra = sampler.sample(batch_size=B_cal - presence_cal.shape[0], mode="bernoulli")
        presence_cal = torch.cat([presence_cal, extra], dim=0)

    with torch.no_grad():
        emb_cal = bank(batch_cal["modalities"], presence_cal)
        reprs_cal = mbt(emb_cal, presence_cal)
        alphas_cal = ehb(reprs_cal, presence_cal)
        combined_cal = combiner(
            alphas_cal["per_modality_alpha"], alphas_cal["global_alpha"], presence_cal,
        )
        cal_scores = compute_score(
            combined_cal, batch_cal["label"], lambda_u=0.5, num_classes=K,
        )

    calib = MondrianCalibrator(
        num_modalities=M, num_classes=K, lambda_u=0.5, alpha_target=0.2,
    )
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        info = calib.fit(cal_scores, presence_cal)

    # Contract 2: fit returned a dict with the right keys.
    assert {"quantiles", "counts", "underpopulated", "insufficient_for_guarantee",
            "merged_into", "alpha_target"} <= set(info.keys())

    # Contract 3: predict_set output is bool of the right shape.
    with torch.no_grad():
        per_class_cal = compute_score(
            combined_cal, "all", lambda_u=0.5, num_classes=K,
        )
    sets = calib.predict_set(per_class_cal, presence_cal)
    assert sets.shape == (B_cal, K)
    assert sets.dtype == torch.bool

    # Contract 6: coverage_report fields are numeric and in range.
    report = calib.coverage_report(per_class_cal, presence_cal, batch_cal["label"])
    assert 0.0 <= report["marginal_coverage"] <= 1.0
    assert 0.0 <= report["marginal_avg_set_size"] <= K
