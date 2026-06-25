"""Validation tests for Module 2 (Modality Encoders).

Implements all seven tests from Section 2.6 of MCCF_Module_Specifications.md
plus a few extra sanity checks that fall out naturally from the design.
"""

from __future__ import annotations

import io
import warnings
from pathlib import Path

import pytest
import torch

from mccf.encoders import (
    ImageEncoder,
    ModalityEncoder,
    MultiModalEncoderBank,
    SequenceEncoder,
    TabularEncoder,
    build_bank_from_config,
    build_encoder,
    load_encoder_config,
)


# --------------------------------------------------------------------- #
# Fixtures and helpers                                                   #
# --------------------------------------------------------------------- #
EMBED_DIM = 32
BATCH = 8


def _all_encoders() -> list[ModalityEncoder]:
    """Build one of each concrete encoder for the parametrised tests."""
    return [
        TabularEncoder(
            input_dim=16, embedding_dim=EMBED_DIM,
            hidden_dims=[32, 32], modality_name="tab", dropout=0.0,
        ),
        SequenceEncoder(
            vocab_size=100, embedding_dim=EMBED_DIM, num_layers=2,
            num_heads=4, max_length=12, modality_name="seq", dropout=0.0,
        ),
        # Use small_cnn so tests don't need internet for pretrained weights.
        ImageEncoder(
            embedding_dim=EMBED_DIM, backbone="small_cnn",
            modality_name="img", pretrained=False, in_channels=3,
        ),
    ]


def _random_input_for(enc: ModalityEncoder, batch: int = BATCH) -> torch.Tensor:
    """Return a random input tensor with the expected shape and dtype."""
    if isinstance(enc, TabularEncoder):
        return torch.randn(batch, enc.input_dim)
    if isinstance(enc, SequenceEncoder):
        # Avoid the pad token to ensure non-zero output for present samples.
        return torch.randint(
            low=1, high=enc.vocab_size, size=(batch, enc.max_length)
        )
    if isinstance(enc, ImageEncoder):
        return torch.randn(batch, enc.in_channels, 28, 28)
    raise TypeError(f"unknown encoder type {type(enc).__name__}")


# --------------------------------------------------------------------- #
# Test 1: output shape                                                   #
# --------------------------------------------------------------------- #
@pytest.mark.parametrize("enc", _all_encoders(), ids=lambda e: type(e).__name__)
def test_1_output_shape(enc: ModalityEncoder) -> None:
    enc.eval()
    x = _random_input_for(enc)
    present = torch.ones(BATCH, dtype=torch.bool)
    out = enc(x, present)
    assert out.shape == (BATCH, EMBED_DIM)


# --------------------------------------------------------------------- #
# Test 2: zero output for absent modalities                              #
# --------------------------------------------------------------------- #
@pytest.mark.parametrize("enc", _all_encoders(), ids=lambda e: type(e).__name__)
def test_2_zero_output_for_absent(enc: ModalityEncoder) -> None:
    enc.eval()
    x = _random_input_for(enc)
    present = torch.tensor(
        [True, False, True, False, True, False, True, False],
        dtype=torch.bool,
    )
    out = enc(x, present)
    assert torch.all(out[~present] == 0), \
        "absent-modality rows must be exactly zero"


# --------------------------------------------------------------------- #
# Test 3: non-zero output for present modalities                         #
# --------------------------------------------------------------------- #
@pytest.mark.parametrize("enc", _all_encoders(), ids=lambda e: type(e).__name__)
def test_3_nonzero_output_for_present(enc: ModalityEncoder) -> None:
    enc.eval()
    torch.manual_seed(0)
    x = _random_input_for(enc)
    present = torch.ones(BATCH, dtype=torch.bool)
    out = enc(x, present)
    # No row should be exactly the zero vector.
    row_norms = out.abs().sum(dim=1)
    assert torch.all(row_norms > 0), \
        f"present-modality rows must not vanish; norms={row_norms.tolist()}"


# --------------------------------------------------------------------- #
# Test 4: gradient flow                                                  #
# --------------------------------------------------------------------- #
@pytest.mark.parametrize("enc", _all_encoders(), ids=lambda e: type(e).__name__)
def test_4_gradient_flow(enc: ModalityEncoder) -> None:
    enc.train()
    if isinstance(enc, SequenceEncoder):
        # For sequence encoder, input gradients flow through the embedding
        # lookup, not the integer IDs themselves; check encoder parameter
        # grads and the gating instead.
        x = _random_input_for(enc)
        present = torch.tensor(
            [True, True, False, False, True, True, False, False],
            dtype=torch.bool,
        )
        out = enc(x, present)
        loss = out.sum()
        loss.backward()
        # Absent rows must be exactly zero (no NaN, no surprise gradients
        # leaking through; the gate guarantees this by construction).
        assert torch.all(out[~present] == 0)
        # Some encoder parameter has a non-zero gradient.
        any_nonzero = any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in enc.parameters()
            if p.requires_grad
        )
        assert any_nonzero, \
            "expected at least one encoder parameter to have a non-zero grad"
        return

    x = _random_input_for(enc).requires_grad_(True)
    present = torch.tensor(
        [True, True, False, False, True, True, False, False],
        dtype=torch.bool,
    )
    out = enc(x, present)
    loss = out.sum()
    loss.backward()

    # Gradients exist and are finite.
    assert x.grad is not None
    assert torch.isfinite(x.grad).all(), "gradient contains NaN/Inf"

    # Input gradient must be exactly zero for absent rows (the gate kills
    # any contribution downstream).
    assert torch.all(x.grad[~present] == 0), \
        "input gradient for absent rows must be exactly zero"
    # And non-zero for at least one present row.
    assert x.grad[present].abs().sum() > 0, \
        "input gradient for present rows must be non-zero"


# --------------------------------------------------------------------- #
# Test 5: deterministic with fixed seed                                  #
# --------------------------------------------------------------------- #
@pytest.mark.parametrize("enc_factory", [
    lambda: TabularEncoder(input_dim=16, embedding_dim=EMBED_DIM,
                            hidden_dims=[32, 32], modality_name="tab",
                            dropout=0.0),
    lambda: SequenceEncoder(vocab_size=100, embedding_dim=EMBED_DIM,
                             num_layers=2, num_heads=4, max_length=12,
                             modality_name="seq", dropout=0.0),
    lambda: ImageEncoder(embedding_dim=EMBED_DIM, backbone="small_cnn",
                          modality_name="img", pretrained=False,
                          in_channels=3),
], ids=["TabularEncoder", "SequenceEncoder", "ImageEncoder"])
def test_5_deterministic_with_fixed_seed(enc_factory) -> None:
    torch.manual_seed(42)
    enc_a = enc_factory()
    torch.manual_seed(42)
    enc_b = enc_factory()
    enc_a.eval()
    enc_b.eval()

    # Identical inputs.
    torch.manual_seed(123)
    x = _random_input_for(enc_a)
    present = torch.ones(BATCH, dtype=torch.bool)

    out_a = enc_a(x, present)
    out_b = enc_b(x, present)
    assert torch.equal(out_a, out_b), \
        "two encoders with the same seed must produce identical outputs"

    # And a second pass through the same encoder is identical too.
    out_a2 = enc_a(x, present)
    assert torch.equal(out_a, out_a2), \
        "repeated forward passes in eval mode must be identical"


# --------------------------------------------------------------------- #
# Test 6: bank parallelism                                               #
# --------------------------------------------------------------------- #
def test_6_bank_parallelism() -> None:
    """M=4 bank: shape is (B, 4, d) and each slice matches the individual."""
    encoders = [
        TabularEncoder(input_dim=10, embedding_dim=EMBED_DIM,
                        hidden_dims=[16], modality_name="a", dropout=0.0),
        TabularEncoder(input_dim=20, embedding_dim=EMBED_DIM,
                        hidden_dims=[16], modality_name="b", dropout=0.0),
        TabularEncoder(input_dim=5, embedding_dim=EMBED_DIM,
                        hidden_dims=[16], modality_name="c", dropout=0.0),
        TabularEncoder(input_dim=8, embedding_dim=EMBED_DIM,
                        hidden_dims=[16], modality_name="d", dropout=0.0),
    ]
    bank = MultiModalEncoderBank(encoders)
    bank.eval()

    modalities = {
        "a": torch.randn(BATCH, 10),
        "b": torch.randn(BATCH, 20),
        "c": torch.randn(BATCH, 5),
        "d": torch.randn(BATCH, 8),
    }
    present_mask = torch.tensor(
        [
            [True,  True,  True,  True],
            [True,  False, True,  False],
            [False, True,  False, True],
            [True,  True,  False, False],
            [False, False, True,  True],
            [True,  False, False, True],
            [False, True,  True,  False],
            [True,  True,  True,  False],
        ],
        dtype=torch.bool,
    )

    out = bank(modalities, present_mask)
    assert out.shape == (BATCH, 4, EMBED_DIM)

    # Slice-wise equivalence: out[:, m] == encoders[m](modalities[name], present_mask[:, m]).
    for m_idx, enc in enumerate(encoders):
        ref = enc(modalities[enc.modality_name], present_mask[:, m_idx])
        assert torch.equal(out[:, m_idx, :], ref), \
            f"slice {m_idx} ('{enc.modality_name}') does not match individual call"


# --------------------------------------------------------------------- #
# Test 7: pretrained backbone loading                                    #
# --------------------------------------------------------------------- #
def test_7_pretrained_backbone_loading() -> None:
    """Loading a state_dict into a torchvision-backed encoder produces
    no missing/unexpected keys, and fine-tuning is enabled by default."""
    # Save a clean state from one encoder and reload it into another.
    src = ImageEncoder(
        embedding_dim=EMBED_DIM, backbone="resnet18",
        modality_name="img", pretrained=False, in_channels=3,
    )
    buf = io.BytesIO()
    torch.save(src.state_dict(), buf)
    buf.seek(0)

    dst = ImageEncoder(
        embedding_dim=EMBED_DIM, backbone="resnet18",
        modality_name="img", pretrained=False, in_channels=3,
    )
    state = torch.load(buf, weights_only=True)
    missing, unexpected = dst.load_state_dict(state, strict=False)
    assert missing == [], f"unexpected missing keys: {missing}"
    assert unexpected == [], f"unexpected extra keys: {unexpected}"

    # Fine-tuning is enabled by default: every parameter requires grad.
    require_grad = [p.requires_grad for p in dst.parameters()]
    assert all(require_grad), \
        "default ImageEncoder must have all parameters trainable (fine-tune)"

    # Freezing the backbone disables grad only on the backbone, not the
    # projection head.
    frozen = ImageEncoder(
        embedding_dim=EMBED_DIM, backbone="resnet18",
        modality_name="img", pretrained=False, in_channels=3,
        freeze_backbone=True,
    )
    assert all(not p.requires_grad for p in frozen.backbone.parameters()), \
        "freeze_backbone=True must turn off requires_grad on backbone"
    assert all(p.requires_grad for p in frozen.projection.parameters()), \
        "the projection head must remain trainable when backbone is frozen"


# --------------------------------------------------------------------- #
# Additional sanity checks                                                #
# --------------------------------------------------------------------- #
def test_extra_bank_rejects_mismatched_embedding_dim() -> None:
    encoders = [
        TabularEncoder(input_dim=4, embedding_dim=8,  hidden_dims=[],
                        modality_name="a", dropout=0.0),
        TabularEncoder(input_dim=4, embedding_dim=16, hidden_dims=[],
                        modality_name="b", dropout=0.0),
    ]
    with pytest.raises(ValueError, match="embedding_dim"):
        MultiModalEncoderBank(encoders)


def test_extra_bank_rejects_duplicate_modality_name() -> None:
    encoders = [
        TabularEncoder(input_dim=4, embedding_dim=8, hidden_dims=[],
                        modality_name="x", dropout=0.0),
        TabularEncoder(input_dim=4, embedding_dim=8, hidden_dims=[],
                        modality_name="x", dropout=0.0),
    ]
    with pytest.raises(ValueError, match="duplicate"):
        MultiModalEncoderBank(encoders)


def test_extra_factory_builds_synthetic_bank_from_yaml() -> None:
    bank = build_bank_from_config("synthetic")
    assert bank.num_modalities == 4
    assert bank.embedding_dim == 64
    assert bank.modality_names == (
        "modality_0", "modality_1", "modality_2", "modality_3"
    )

    # Functional round-trip: feed random data through the bank.
    bank.eval()
    modalities = {f"modality_{m}": torch.randn(4, 32) for m in range(4)}
    presence = torch.tensor(
        [
            [True,  True,  True,  True],
            [True,  False, True,  False],
            [False, True,  False, True],
            [False, False, False, False],
        ],
        dtype=torch.bool,
    )
    out = bank(modalities, presence)
    assert out.shape == (4, 4, 64)
    # Last row has no present modalities -> all zero.
    assert torch.all(out[3] == 0)


def test_extra_factory_pins_modality_order() -> None:
    bank = build_bank_from_config(
        "synthetic", modality_order=["modality_3", "modality_0"]
    )
    assert bank.modality_names == ("modality_3", "modality_0")


def test_extra_factory_rejects_unknown_dataset() -> None:
    with pytest.raises(KeyError, match="not found"):
        build_bank_from_config("nonexistent_dataset")


def test_extra_factory_rejects_unknown_encoder_type() -> None:
    with pytest.raises(ValueError, match="unknown encoder type"):
        build_encoder("x", {"type": "made_up", "embedding_dim": 8})


def test_extra_yaml_loads_all_documented_datasets() -> None:
    cfg = load_encoder_config()
    encoders_section = cfg["encoders"]
    for ds in ("avmnist", "mm_imdb", "cmu_mosei", "iemocap", "synthetic"):
        assert ds in encoders_section, f"missing dataset entry: {ds}"


def test_extra_small_cnn_handles_one_channel() -> None:
    enc = ImageEncoder(
        embedding_dim=32, backbone="small_cnn",
        modality_name="img", pretrained=False, in_channels=1,
    )
    x = torch.randn(4, 1, 28, 28)
    present = torch.tensor([True, False, True, False], dtype=torch.bool)
    out = enc(x, present)
    assert out.shape == (4, 32)
    assert torch.all(out[~present] == 0)


def test_extra_sequence_encoder_handles_all_padding_sample() -> None:
    """A row that's all padding tokens must not produce NaN; it will be
    gated to zero by the presence mask in any realistic call site, but
    the encoder must still produce a finite intermediate."""
    enc = SequenceEncoder(
        vocab_size=100, embedding_dim=16, num_layers=1, num_heads=2,
        max_length=8, modality_name="seq", dropout=0.0, pad_token_id=0,
    )
    enc.eval()
    x = torch.zeros(4, 8, dtype=torch.long)  # all padding
    x[0, :3] = torch.tensor([5, 6, 7])       # one row has real tokens
    present = torch.tensor([True, False, False, True], dtype=torch.bool)
    out = enc(x, present)
    assert torch.isfinite(out).all()
    assert torch.all(out[~present] == 0)
