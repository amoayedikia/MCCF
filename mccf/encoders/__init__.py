"""MCCF Module 2: Modality Encoders.

Public API. Concrete encoder classes plus a build-from-config factory.

Example
-------
>>> from mccf.encoders import (
...     ModalityEncoder, TabularEncoder, SequenceEncoder, ImageEncoder,
...     MultiModalEncoderBank, build_bank_from_config,
... )
>>> bank = build_bank_from_config("mm_imdb")  # reads configs/encoders.yaml
>>> emb = bank(modalities_dict, presence_mask)  # (B, M, d)
"""

from .base import ModalityEncoder
from .tabular import TabularEncoder
from .sequence import SequenceEncoder
from .image import ImageEncoder
from .bank import MultiModalEncoderBank
from .factory import (
    build_encoder,
    build_bank,
    build_bank_from_config,
    load_encoder_config,
)

__all__ = [
    "ModalityEncoder",
    "TabularEncoder",
    "SequenceEncoder",
    "ImageEncoder",
    "MultiModalEncoderBank",
    "build_encoder",
    "build_bank",
    "build_bank_from_config",
    "load_encoder_config",
]
