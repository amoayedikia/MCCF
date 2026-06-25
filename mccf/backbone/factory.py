"""Build a ``BottleneckTransformer`` from the YAML configuration (Section 3.5).

The configuration file ``configs/mbt.yaml`` defines a single set of MBT
hyperparameters that apply to every dataset, plus per-dataset overrides
when needed.

Example layout::

    defaults:
      num_layers: 12
      fusion_start_layer: 8
      num_bottleneck_tokens: 4
      num_heads: 8
      mlp_ratio: 4.0
      dropout: 0.1

    datasets:
      mm_imdb:
        num_modalities: 2
        embedding_dim: 256
      cmu_mosei:
        num_modalities: 3
        embedding_dim: 256
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

import yaml

from .mbt import BottleneckTransformer


DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
    "configs",
    "mbt.yaml",
)


def load_backbone_config(path: Optional[str] = None) -> Dict[str, Any]:
    """Load the YAML configuration; falls back to the packaged default path."""
    p = path or DEFAULT_CONFIG_PATH
    with open(p, "r") as f:
        return yaml.safe_load(f)


def build_backbone(
    num_modalities: int,
    embedding_dim: int,
    **overrides: Any,
) -> BottleneckTransformer:
    """Programmatic constructor with optional keyword overrides."""
    return BottleneckTransformer(
        num_modalities=num_modalities,
        embedding_dim=embedding_dim,
        **overrides,
    )


def build_backbone_from_config(
    dataset_name: str, config_path: Optional[str] = None
) -> BottleneckTransformer:
    """Build a backbone for ``dataset_name`` from the YAML configuration."""
    cfg = load_backbone_config(config_path)
    defaults = dict(cfg.get("defaults", {}))
    datasets = cfg.get("datasets", {})
    if dataset_name not in datasets:
        raise KeyError(
            f"dataset '{dataset_name}' not found in configuration; "
            f"available: {sorted(datasets.keys())}"
        )
    params = {**defaults, **datasets[dataset_name]}
    if "num_modalities" not in params or "embedding_dim" not in params:
        raise KeyError(
            f"dataset '{dataset_name}' must define 'num_modalities' and "
            f"'embedding_dim' in the configuration"
        )
    return BottleneckTransformer(**params)
