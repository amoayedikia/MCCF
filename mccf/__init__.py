"""MCCF reference implementation.

Implemented modules:

* :mod:`mccf.data`       -- Module 1: Data and Masking Utilities
* :mod:`mccf.encoders`   -- Module 2: Modality Encoders
* :mod:`mccf.backbone`   -- Module 3: Multimodal Bottleneck Transformer (MBT) Backbone
* :mod:`mccf.evidential` -- Module 4: Evidential Heads
* :mod:`mccf.combiner`   -- Module 5: Dempster-Shafer Combiner
* :mod:`mccf.loss`       -- Module 6: Loss Functions
* :mod:`mccf.conformal`  -- Module 7: Mondrian Conformal Calibrator
* :mod:`mccf.harness`    -- Module 8: Training and Evaluation Harness
"""

from . import (
    backbone, combiner, conformal, data, encoders, evidential, harness, loss,
)

__version__ = "1.0.0"

__all__ = [
    "data", "encoders", "backbone", "evidential", "combiner",
    "loss", "conformal", "harness",
]
