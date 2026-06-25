"""Validation tests for Module 3 (BottleneckTransformer).

One test per item in Section 3.6 of ``MCCF_Module_Specifications.md``.
Run with ``pytest -q tests/test_module3.py`` from the repository root.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys

import pytest
import torch

# Make the package importable when running pytest from the repo root.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mccf.backbone import BottleneckTransformer, build_backbone_from_config


# ---------------------------------------------------------------- fixtures


def _seed(seed: int = 0) -> None:
    torch.manual_seed(seed)


def _make_model(
    M: int = 4,
    d: int = 256,
    L: int = 12,
    Lf: int = 8,
    n_bot: int = 4,
    heads: int = 8,
    dropout: float = 0.0,
) -> BottleneckTransformer:
    return BottleneckTransformer(
        num_modalities=M,
        embedding_dim=d,
        num_layers=L,
        fusion_start_layer=Lf,
        num_bottleneck_tokens=n_bot,
        num_heads=heads,
        dropout=dropout,
    )


# --------------------------------------------------------------- Test 1


def test_1_output_shapes():
    """Test 1: With M=4, B=4, d=256, batch 8, global is (8, 256) and
    per-modality is (8, 4, 256)."""
    _seed(0)
    model = _make_model(M=4, d=256, n_bot=4)
    model.eval()
    emb = torch.randn(8, 4, 256)
    mask = torch.ones(8, 4, dtype=torch.bool)
    out = model(emb, mask)
    assert out["global"].shape == (8, 256)
    assert out["per_modality"].shape == (8, 4, 256)


# --------------------------------------------------------------- Test 2


def test_2_absent_modality_zeroing():
    """Test 2: With some False entries in the presence mask, the per-modality
    output is exactly zero for absent modalities."""
    _seed(1)
    model = _make_model(M=4, d=64, L=4, Lf=3, n_bot=2, heads=4)
    model.eval()
    emb = torch.randn(6, 4, 64)
    mask = torch.tensor(
        [
            [True, True, True, True],
            [True, False, True, False],
            [False, True, False, True],
            [True, True, False, False],
            [False, False, True, True],
            [True, False, False, False],
        ]
    )
    # Spec: "absent modalities are represented by zero tensors of the correct
    # shape, not by missing keys" — zero out the embedding for absent rows to
    # match the upstream invariant from Modules 1/2.
    emb = emb * mask.unsqueeze(-1).float()
    out = model(emb, mask)
    pm = out["per_modality"]
    # Rows where mask is False must be exactly zero.
    assert torch.all(pm[~mask] == 0.0), "per_modality output not zero for absent modalities"
    # Rows where mask is True should be (overwhelmingly) non-zero.
    assert not torch.all(pm[mask] == 0.0), "per_modality output unexpectedly zero for present modalities"


# --------------------------------------------------------------- Test 3


def test_3_stream_isolation_in_early_layers():
    """Test 3: For layers below L_f, the post-layer representations of other
    modality streams are identical between two runs that differ only in one
    modality's embedding."""
    _seed(2)
    model = _make_model(M=4, d=64, L=12, Lf=8, n_bot=4, heads=4)
    model.eval()
    emb1 = torch.randn(3, 4, 64)
    emb2 = emb1.clone()
    emb2[:, 0, :] = torch.randn(3, 64)  # perturb modality 0 only
    mask = torch.ones(3, 4, dtype=torch.bool)
    out1 = model(emb1, mask, return_layer_outputs=True)
    out2 = model(emb2, mask, return_layer_outputs=True)
    # Layers 0..Lf-2 (0-indexed) are stream-isolated.
    Lf_idx = model._fusion_start_idx
    for ell in range(Lf_idx):
        h1 = out1["layer_modality"][ell]
        h2 = out2["layer_modality"][ell]
        # Modality 0 should differ; modalities 1..M-1 should be identical.
        assert not torch.allclose(h1[:, 0], h2[:, 0]), (
            f"layer {ell}: modality 0 unexpectedly unchanged"
        )
        for m in range(1, model.num_modalities):
            assert torch.allclose(h1[:, m], h2[:, m], atol=1e-6), (
                f"layer {ell}: modality {m} leaked changes from modality 0"
            )


# --------------------------------------------------------------- Test 4


def test_4_cross_modal_flow_in_late_layers():
    """Test 4: For layers at or after L_f, the bottleneck tokens differ and
    other modality streams' representations are also affected (via the
    bottleneck)."""
    _seed(3)
    model = _make_model(M=4, d=64, L=12, Lf=8, n_bot=4, heads=4)
    model.eval()
    emb1 = torch.randn(3, 4, 64)
    emb2 = emb1.clone()
    emb2[:, 0, :] = torch.randn(3, 64)
    mask = torch.ones(3, 4, dtype=torch.bool)
    out1 = model(emb1, mask, return_layer_outputs=True)
    out2 = model(emb2, mask, return_layer_outputs=True)
    Lf_idx = model._fusion_start_idx
    # Bottleneck must differ at the *output* of layer Lf (cross-modal flow
    # begins here: bottleneck attends to modality 0 in that layer).
    b1_lf = out1["layer_bottleneck"][Lf_idx]
    b2_lf = out2["layer_bottleneck"][Lf_idx]
    assert not torch.allclose(b1_lf, b2_lf, atol=1e-6), (
        "bottleneck unchanged at L_f despite modality-0 perturbation"
    )
    # At least one of the *other* modality streams must differ at the final
    # fusion layer (the bottleneck has had time to propagate the change).
    h1_last = out1["layer_modality"][-1]
    h2_last = out2["layer_modality"][-1]
    other_diff = any(
        not torch.allclose(h1_last[:, m], h2_last[:, m], atol=1e-6)
        for m in range(1, model.num_modalities)
    )
    assert other_diff, (
        "no other modality stream was affected by modality 0 via the bottleneck"
    )


# --------------------------------------------------------------- Test 5


def test_5_no_cross_stream_leakage_in_late_layers():
    """Test 5: In layer L_f, modality 2's tokens have zero attention weight
    on modality 0's tokens (cross-modal flow goes through the bottleneck
    only)."""
    _seed(4)
    M, d = 4, 64
    model = _make_model(M=M, d=d, L=12, Lf=8, n_bot=4, heads=4)
    model.eval()
    emb = torch.randn(2, M, d)
    mask = torch.ones(2, M, dtype=torch.bool)
    out = model(emb, mask, return_attn_weights=True)
    Lf_idx = model._fusion_start_idx
    attn_lf = out["attn_weights"][Lf_idx]  # (B, H, T, T)
    # Row 2 (modality 2 as query) must have zero attention to column 0
    # (modality 0 as key) for cross-modal attention.
    weights = attn_lf[:, :, 2, 0]
    assert torch.all(weights.abs() < 1e-6), (
        f"modality 2 attends to modality 0 with weight {weights.max().item():.3e}"
    )


# --------------------------------------------------------------- Test 6


def test_6_bottleneck_masking_under_modality_absence():
    """Test 6: With modality 1 absent, the bottleneck tokens assign zero
    attention weight to modality 1's tokens."""
    _seed(5)
    M, n_bot, d = 4, 4, 64
    model = _make_model(M=M, d=d, L=12, Lf=8, n_bot=n_bot, heads=4)
    model.eval()
    emb = torch.randn(2, M, d)
    mask = torch.tensor([[True, False, True, True], [True, False, True, True]])
    emb = emb * mask.unsqueeze(-1).float()
    out = model(emb, mask, return_attn_weights=True)
    Lf_idx = model._fusion_start_idx
    attn_lf = out["attn_weights"][Lf_idx]  # (B, H, M+n_bot, M+n_bot)
    # Bottleneck queries occupy rows M..M+n_bot-1; modality 1 key is column 1.
    bot_to_mod1 = attn_lf[:, :, M : M + n_bot, 1]
    assert torch.all(bot_to_mod1.abs() < 1e-6), (
        f"bottleneck attends to absent modality 1 with weight "
        f"{bot_to_mod1.max().item():.3e}"
    )


# --------------------------------------------------------------- Test 7


def test_7_identity_token_contribution():
    """Test 7: Identical embeddings for two modalities with different
    identity tokens produce a different bottleneck output (identity tokens
    are not silently ignored)."""
    _seed(6)
    M, d = 4, 32
    model = _make_model(M=M, d=d, L=4, Lf=3, n_bot=2, heads=4)
    model.eval()
    emb = torch.randn(2, M, d)
    # Make modalities 0 and 1 have identical embeddings.
    emb[:, 1, :] = emb[:, 0, :]
    mask = torch.ones(2, M, dtype=torch.bool)

    out_a = model(emb, mask)
    global_a = out_a["global"].clone()

    # Modify the identity tokens for modalities 0 and 1 specifically.
    with torch.no_grad():
        model.modality_identity_tokens[0] = torch.randn(d)
        model.modality_identity_tokens[1] = torch.randn(d)
    out_b = model(emb, mask)
    global_b = out_b["global"]

    assert not torch.allclose(global_a, global_b, atol=1e-6), (
        "global bottleneck output unchanged when identity tokens were modified"
    )


# --------------------------------------------------------------- Test 8


def test_8_gradient_flow_under_modality_absence():
    """Test 8: With one modality absent for the entire batch, gradients with
    respect to that modality's identity token are exactly zero."""
    _seed(7)
    M, d = 4, 32
    model = _make_model(M=M, d=d, L=4, Lf=3, n_bot=2, heads=4)
    model.train()
    emb = torch.randn(8, M, d, requires_grad=True)
    mask = torch.tensor([[True, True, False, True]] * 8)  # modality 2 absent
    emb_in = emb * mask.unsqueeze(-1).float()
    out = model(emb_in, mask)
    loss = out["global"].pow(2).sum() + out["per_modality"].pow(2).sum()
    loss.backward()
    grad_id = model.modality_identity_tokens.grad
    assert grad_id is not None
    # Modality 2 identity must have exactly zero gradient.
    assert torch.all(grad_id[2] == 0.0), (
        f"modality 2 identity token received non-zero gradient: "
        f"max abs {grad_id[2].abs().max().item():.3e}"
    )
    # Other identities should have non-zero gradients.
    for m in [0, 1, 3]:
        assert grad_id[m].abs().sum() > 0, (
            f"modality {m} identity token unexpectedly has zero gradient"
        )


# --------------------------------------------------------------- Test 9


def test_9_cross_modal_cost_is_linear_in_M():
    """Test 9: Sanity check on the bottleneck design — the number of
    cross-modal attention entries in the fusion layers scales linearly with
    M, not quadratically.

    We count permitted (allow=True) entries in the bottleneck-fusion mask
    and verify they scale as O(M) (modality self-attention + 2*M*n_bot
    cross + n_bot^2) rather than O(M^2)."""
    n_bot, d, L, Lf = 4, 16, 2, 1
    counts = {}
    for M in [2, 4, 8, 16]:
        model = BottleneckTransformer(
            num_modalities=M,
            embedding_dim=d,
            num_layers=L,
            fusion_start_layer=Lf,
            num_bottleneck_tokens=n_bot,
            num_heads=4,
        )
        mask = torch.ones(1, M, dtype=torch.bool)
        allow = model._build_allow_mask(mask, is_fusion_layer=True)  # (1, T, T)
        # Strip the safety "diagonal-only for absent rows" augmentation: with
        # all modalities present, the structural mask already covers the
        # diagonal, so the count is exactly the structural count.
        permitted = int(allow.sum().item())
        counts[M] = permitted
        # Theoretical structural count: M (modality self) + 2*M*n_bot
        # (modality<->bottleneck) + n_bot^2 (bottleneck self).
        expected = M + 2 * M * n_bot + n_bot * n_bot
        assert permitted == expected, (
            f"M={M}: permitted={permitted} but expected={expected}"
        )

    # Doubling M should approximately double the count (linear scaling).
    # Specifically count(2M) / count(M) -> 2 as M grows.
    ratio_2_4 = counts[4] / counts[2]
    ratio_4_8 = counts[8] / counts[4]
    ratio_8_16 = counts[16] / counts[8]
    # All ratios should be between 1.5 and 2.5 (linear, not quadratic which
    # would give ratios near 4).
    for r in (ratio_2_4, ratio_4_8, ratio_8_16):
        assert 1.5 < r < 2.5, f"unexpected scaling ratio {r:.3f}"


# --------------------------------------------------------- bonus: config


def test_build_from_yaml_config():
    """Smoke test that the YAML-driven factory builds a usable model."""
    model = build_backbone_from_config("synthetic")
    model.eval()
    emb = torch.randn(4, model.num_modalities, model.embedding_dim)
    mask = torch.ones(4, model.num_modalities, dtype=torch.bool)
    out = model(emb, mask)
    assert out["global"].shape == (4, model.embedding_dim)
    assert out["per_modality"].shape == (4, model.num_modalities, model.embedding_dim)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
