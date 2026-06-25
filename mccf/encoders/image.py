"""Image encoder wrapping torchvision backbones (Module 2, Section 2.2).

Supports the canonical backbones called out by the spec (ResNet-50 and
ViT-B/16) plus smaller variants useful for compact benchmark images
(ResNet-18, and a from-scratch ``"small_cnn"`` suitable for AVMNIST-style
28x28 inputs).

Pretrained backbones are fine-tuned end-to-end by default, per Section 2.4
of the spec. The ``freeze_backbone`` flag exposes the alternative.
"""

from __future__ import annotations

from typing import Callable

import torch
from torch import nn

from .base import ModalityEncoder

# Torchvision is an optional import in principle, but the spec mandates
# it for ImageEncoder; we import it eagerly and raise a clear error if
# missing.
try:
    import torchvision  # noqa: F401
    from torchvision import models as tv_models
except ImportError as exc:  # pragma: no cover - environment-dependent
    raise ImportError(
        "ImageEncoder requires torchvision. Install with "
        "`pip install torchvision`."
    ) from exc


# --------------------------------------------------------------------- #
# A tiny built-in CNN for low-resolution benchmark images (e.g. AVMNIST). #
# Avoids any network dependency for testing and small datasets.           #
# --------------------------------------------------------------------- #
class _SmallCNN(nn.Module):
    """4-conv-block CNN. Input expected at 28x28 (single or 3 channel).

    Uses GroupNorm (not BatchNorm) so that absent samples in a batch do
    not leak gradients into other samples through batch statistics. This
    matters in the modality-dropout setting because BN couples present
    and absent samples both in the running stats and in the per-batch
    normalisation, which would also corrupt the absent-modality zeroing
    invariant on the gradient side.
    """

    def __init__(self, in_channels: int = 3, feature_dim: int = 128) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.feature_dim = feature_dim
        c1, c2, c3 = 32, 64, 128
        # GroupNorm with 8 groups is the standard choice for small CNNs.
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=8, num_channels=c1),
            nn.GELU(),
            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=8, num_channels=c2),
            nn.GELU(),
            nn.MaxPool2d(2),                 # 14x14
            nn.Conv2d(c2, c3, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=8, num_channels=c3),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),         # global pool -> (B, c3, 1, 1)
        )
        self.proj = nn.Linear(c3, feature_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.features(x).flatten(1)  # (B, c3)
        return self.proj(f)              # (B, feature_dim)


# --------------------------------------------------------------------- #
# Factory: backbone name -> (nn.Module, feature_dim).                     #
# --------------------------------------------------------------------- #
def _build_backbone(
    backbone: str,
    pretrained: bool,
    in_channels: int,
) -> tuple[nn.Module, int]:
    """Construct the backbone and return the model + feature dimensionality.

    The returned module must produce a ``(B, feature_dim)`` tensor when
    called on a ``(B, in_channels, H, W)`` input; the final classification
    head of stock torchvision models is stripped so that we operate on the
    penultimate-layer pooled representation.
    """
    name = backbone.lower()
    if name == "small_cnn":
        # Bypasses torchvision entirely. Useful for testing and AVMNIST.
        feature_dim = 128
        return _SmallCNN(in_channels=in_channels, feature_dim=feature_dim), feature_dim

    if name in {"resnet18", "resnet50"}:
        ctor = tv_models.resnet18 if name == "resnet18" else tv_models.resnet50
        weights = "DEFAULT" if pretrained else None
        model = ctor(weights=weights)
        if in_channels != 3:
            # Replace the first conv with one accepting the requested channel
            # count. Pretrained weights are dropped on the first layer in
            # this case (they don't apply to a different channel count).
            model.conv1 = nn.Conv2d(
                in_channels,
                model.conv1.out_channels,
                kernel_size=model.conv1.kernel_size,
                stride=model.conv1.stride,
                padding=model.conv1.padding,
                bias=False,
            )
        feature_dim = model.fc.in_features
        # Strip the classification head; the encoder's projection layer
        # replaces it.
        model.fc = nn.Identity()
        return model, feature_dim

    if name in {"vit_b_16", "vit-b-16", "vit_b16"}:
        weights = "DEFAULT" if pretrained else None
        model = tv_models.vit_b_16(weights=weights)
        if in_channels != 3:
            raise ValueError(
                "vit_b_16 backbone only supports 3-channel input"
            )
        feature_dim = model.heads.head.in_features
        model.heads = nn.Identity()
        return model, feature_dim

    raise ValueError(
        f"Unknown backbone '{backbone}'. "
        f"Choose from: small_cnn, resnet18, resnet50, vit_b_16."
    )


class ImageEncoder(ModalityEncoder):
    """Wrap an image backbone and project to the shared embedding space.

    Parameters
    ----------
    embedding_dim : int
        Shared output dimensionality ``d``.
    backbone : str
        One of ``"resnet18"``, ``"resnet50"``, ``"vit_b_16"``, or
        ``"small_cnn"``. The first three are torchvision models; the last
        is the built-in tiny CNN for low-resolution images.
    modality_name : str
        Identifier (typically ``"image"``).
    pretrained : bool, default True
        Whether to initialise torchvision backbones from their public
        pretrained weights. Has no effect for ``"small_cnn"``. When
        running in an environment without network access (e.g. unit
        tests), set this to ``False``.
    freeze_backbone : bool, default False
        If ``True``, the backbone parameters are frozen and only the
        projection layer is trained. The default (``False``) corresponds
        to end-to-end fine-tuning, per Section 2.4 of the spec.
    in_channels : int, default 3
        Number of input channels. ``small_cnn`` and the ResNets support
        ``1`` or ``3``; ``vit_b_16`` requires ``3``.
    """

    def __init__(
        self,
        embedding_dim: int,
        backbone: str,
        modality_name: str,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        in_channels: int = 3,
    ) -> None:
        super().__init__(embedding_dim=embedding_dim, modality_name=modality_name)
        self.backbone_name = backbone
        self.pretrained = bool(pretrained)
        self.freeze_backbone = bool(freeze_backbone)
        self.in_channels = int(in_channels)

        self.backbone, feature_dim = _build_backbone(
            backbone=backbone, pretrained=pretrained, in_channels=in_channels
        )
        self.projection = nn.Linear(feature_dim, embedding_dim)

        if self.freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            raise ValueError(
                f"ImageEncoder('{self.modality_name}') expects input shape "
                f"(B, C, H, W), got {tuple(x.shape)}"
            )
        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"ImageEncoder('{self.modality_name}') expects "
                f"{self.in_channels} channels, got {x.shape[1]}"
            )
        # ViT-B/16 requires 224x224 input; ResNets are flexible; small_cnn
        # expects 28x28 but tolerates anything with adaptive pooling.
        with torch.set_grad_enabled(not self.freeze_backbone or self.training):
            features = self.backbone(x)
        if features.dim() != 2:
            # Some backbones may return non-flat output; reduce to (B, F).
            features = features.flatten(1)
        return self.projection(features)
