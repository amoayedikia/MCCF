"""MCCF Module 3: Multimodal Bottleneck Transformer (MBT) Backbone.

Public API.

Example
-------
>>> from mccf.backbone import BottleneckTransformer, build_backbone_from_config
>>> mbt = BottleneckTransformer(num_modalities=4, embedding_dim=256)
>>> out = mbt(embeddings, presence_mask)           # embeddings: (B,M,d)
>>> out["global"].shape                             # (B, d)
>>> out["per_modality"].shape                       # (B, M, d)
"""

from .attention import MaskedMultiHeadAttention
from .transformer import TransformerBlock
from .mbt import BottleneckTransformer
from .factory import build_backbone, build_backbone_from_config, load_backbone_config

__all__ = [
    "MaskedMultiHeadAttention",
    "TransformerBlock",
    "BottleneckTransformer",
    "build_backbone",
    "build_backbone_from_config",
    "load_backbone_config",
]
