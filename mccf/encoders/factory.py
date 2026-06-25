"""Build encoders from a YAML configuration (Module 2, Section 2.5).

The configuration file lives at ``configs/encoders.yaml`` (path may be
overridden) and is keyed first by dataset name, then by modality name.
Each modality entry specifies a ``type`` (``"tabular"``, ``"sequence"``,
or ``"image"``) plus the constructor arguments for that encoder class.

A single helper ``build_bank_from_config(dataset_name)`` returns a fully
wired :class:`MultiModalEncoderBank` with the modality order matching the
``modality_names`` of the corresponding ``MultiModalDataset`` from Module 1.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from .base import ModalityEncoder
from .bank import MultiModalEncoderBank
from .image import ImageEncoder
from .sequence import SequenceEncoder
from .tabular import TabularEncoder


# Default config path: <repo_root>/configs/encoders.yaml relative to this
# file. Searches upwards from the package directory.
def _default_config_path() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "configs" / "encoders.yaml"
        if candidate.is_file():
            return candidate
    # Fallback: assume the caller will pass an explicit path.
    return Path("configs/encoders.yaml")


def load_encoder_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load and return the parsed encoder configuration YAML.

    Parameters
    ----------
    path : str or Path, optional
        Path to the YAML file. Defaults to ``configs/encoders.yaml``
        searched upward from this module.

    Returns
    -------
    dict
        The parsed configuration. The top level is keyed by dataset name.
    """
    cfg_path = Path(path) if path is not None else _default_config_path()
    if not cfg_path.is_file():
        raise FileNotFoundError(
            f"Encoder config not found at {cfg_path}. "
            f"Pass an explicit path or create configs/encoders.yaml."
        )
    with cfg_path.open("r") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(
            f"Top level of {cfg_path} must be a mapping; got {type(cfg).__name__}"
        )
    return cfg


_ENCODER_TYPES: Mapping[str, type[ModalityEncoder]] = {
    "tabular": TabularEncoder,
    "sequence": SequenceEncoder,
    "image": ImageEncoder,
}


def build_encoder(
    modality_name: str,
    spec: Mapping[str, Any],
) -> ModalityEncoder:
    """Construct a single encoder from a config entry.

    Parameters
    ----------
    modality_name : str
        Name of the modality (e.g. ``"text"``). Passed to the encoder.
    spec : mapping
        Configuration entry. Must contain a ``"type"`` key whose value is
        one of ``"tabular"``, ``"sequence"``, ``"image"``. All other keys
        are forwarded to the encoder constructor.

    Returns
    -------
    ModalityEncoder
    """
    if "type" not in spec:
        raise KeyError(
            f"encoder spec for modality '{modality_name}' must contain 'type'"
        )
    spec = dict(spec)  # shallow copy to avoid mutating caller's dict
    encoder_type = spec.pop("type").lower()
    if encoder_type not in _ENCODER_TYPES:
        raise ValueError(
            f"unknown encoder type '{encoder_type}' for modality "
            f"'{modality_name}'. Choose from {list(_ENCODER_TYPES)}"
        )
    cls = _ENCODER_TYPES[encoder_type]
    return cls(modality_name=modality_name, **spec)


def build_bank(
    dataset_cfg: Mapping[str, Mapping[str, Any]],
    modality_order: Sequence[str] | None = None,
) -> MultiModalEncoderBank:
    """Build a :class:`MultiModalEncoderBank` from a dataset-level config.

    Parameters
    ----------
    dataset_cfg : mapping {modality_name: spec}
        One entry per modality.
    modality_order : sequence of str, optional
        If given, the encoders are added to the bank in this order. This
        is how the caller pins the ``M``-axis order to match the canonical
        modality ordering used by Module 1's ``MultiModalDataset``. If
        ``None``, the bank uses ``dataset_cfg.keys()`` order (insertion
        order, since dicts are ordered in Python 3.7+).

    Returns
    -------
    MultiModalEncoderBank
    """
    if modality_order is None:
        modality_order = list(dataset_cfg.keys())
    missing = [n for n in modality_order if n not in dataset_cfg]
    if missing:
        raise KeyError(
            f"modality_order references modalities not in dataset_cfg: {missing}"
        )
    encoders = [build_encoder(name, dataset_cfg[name]) for name in modality_order]
    return MultiModalEncoderBank(encoders)


def build_bank_from_config(
    dataset_name: str,
    config_path: str | Path | None = None,
    modality_order: Sequence[str] | None = None,
) -> MultiModalEncoderBank:
    """Top-level convenience: build a bank by dataset name from the YAML.

    Parameters
    ----------
    dataset_name : str
        Key under the top-level ``encoders:`` block of the YAML.
    config_path : str or Path, optional
        Override the default ``configs/encoders.yaml`` location.
    modality_order : sequence of str, optional
        Pin the modality ordering (see :func:`build_bank`). Recommended
        usage is to pass the corresponding dataset's ``modality_names``
        attribute from Module 1.

    Returns
    -------
    MultiModalEncoderBank
    """
    full = load_encoder_config(config_path)
    encoders_section = full.get("encoders", full)  # support both layouts
    if dataset_name not in encoders_section:
        raise KeyError(
            f"dataset '{dataset_name}' not found in encoder config. "
            f"Available: {list(encoders_section)}"
        )
    return build_bank(encoders_section[dataset_name], modality_order=modality_order)
