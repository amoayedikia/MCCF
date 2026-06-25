"""The :class:`MultiModalDataset` class.

A thin wrapper around the dataset-specific loaders in
:mod:`mccf.data.loaders`.  Its job is to (i) read the YAML configuration
that names supported datasets and their on-disk layout, (ii) dispatch to
the right loader subclass, and (iii) enforce the universal invariants
listed in Section 1.4 of the module specification.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

import torch
from torch.utils.data import Dataset

from mccf.data.loaders import LOADER_REGISTRY, _DatasetLoader


_DEFAULT_CONFIG_PATH = Path("configs/datasets.yaml")


class MultiModalDataset(Dataset):
    """Multimodal dataset with a uniform ``(modalities, presence, label)`` interface.

    Parameters
    ----------
    name : str
        One of the supported datasets: ``"mm_imdb"``, ``"cmu_mosei"``,
        ``"iemocap"``, ``"avmnist"``, or ``"synthetic"``.
    split : str
        One of ``"train"``, ``"calibration"``, or ``"test"``.
    root : str or pathlib.Path
        Path to the dataset root directory.  Modality, label, presence,
        and split-index files are looked up relative to this directory.
        Ignored for the ``"synthetic"`` dataset.
    config : dict, optional
        Pre-loaded configuration dictionary, structured as in the YAML
        schema (see ``configs/datasets.yaml``).  If supplied, takes
        precedence over ``config_path``.
    config_path : str or pathlib.Path, optional
        Path to the YAML configuration file.  Defaults to
        ``configs/datasets.yaml`` relative to the current working
        directory; only consulted if ``config`` is not given.

    Attributes
    ----------
    num_modalities : int
        Number of modalities :math:`M` for this dataset.
    num_classes : int
        Number of classes :math:`K`.
    modality_names : list of str
        Canonical ordering of modality names (length :math:`M`).
    modality_shapes : dict
        Maps modality name to its tensor shape (excluding batch dim).
    """

    def __init__(
        self,
        name: str,
        split: str,
        root: Union[str, Path] = "",
        config: Optional[Mapping[str, Any]] = None,
        config_path: Optional[Union[str, Path]] = None,
    ) -> None:
        super().__init__()
        if name not in LOADER_REGISTRY:
            raise ValueError(
                f"Unknown dataset {name!r}; supported datasets are "
                f"{sorted(LOADER_REGISTRY)}."
            )
        if split not in {"train", "calibration", "test"}:
            raise ValueError(
                f"split must be 'train', 'calibration', or 'test', got {split!r}."
            )

        if config is None:
            config_path = Path(config_path or _DEFAULT_CONFIG_PATH)
            config = _load_yaml_config(config_path)
        dataset_config = _select_dataset_config(config, name)

        loader_cls = LOADER_REGISTRY[name]
        self._loader: _DatasetLoader = loader_cls(Path(root), split, dataset_config)

        # Mirror the loader's attributes for the public API.
        self._num_modalities: int = self._loader.num_modalities
        self._num_classes: int = self._loader.num_classes
        self._modality_names: list = list(self._loader.modality_names)
        self._modality_shapes: Dict[str, tuple] = dict(self._loader.modality_shapes)

        self._name = name
        self._split = split

    # ----- read-only attributes -------------------------------------------

    @property
    def num_modalities(self) -> int:
        return self._num_modalities

    @property
    def num_classes(self) -> int:
        return self._num_classes

    @property
    def modality_names(self) -> list:
        # Return a copy to preserve "read-only" semantics.
        return list(self._modality_names)

    @property
    def modality_shapes(self) -> Dict[str, tuple]:
        return dict(self._modality_shapes)

    @property
    def name(self) -> str:
        return self._name

    @property
    def split(self) -> str:
        return self._split

    # ----- Dataset interface ---------------------------------------------

    def __len__(self) -> int:
        return len(self._loader)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        modalities, presence_mask, label = self._loader.load_sample(idx)

        # Enforce the universal invariants from Section 1.4.  These are
        # cheap and catch loader bugs early.
        if presence_mask.dtype != torch.bool:
            raise TypeError(
                "presence_mask must be torch.bool, got "
                f"{presence_mask.dtype} (loader bug)."
            )
        if presence_mask.shape != (self._num_modalities,):
            raise ValueError(
                "presence_mask must have shape "
                f"({self._num_modalities},), got {tuple(presence_mask.shape)}."
            )
        if not presence_mask.any():
            raise ValueError(
                f"Sample at index {idx} has an all-zero presence mask "
                "(no modalities present)."
            )
        for m, name in enumerate(self._modality_names):
            tensor = modalities[name]
            expected = self._modality_shapes[name]
            if tuple(tensor.shape) != expected:
                raise ValueError(
                    f"Modality {name!r} returned shape "
                    f"{tuple(tensor.shape)}, expected {expected}."
                )
            if not bool(presence_mask[m].item()):
                # Absent modality: zero-fill invariant.
                if not torch.all(tensor == 0):
                    raise ValueError(
                        f"Modality {name!r} is marked absent for sample "
                        f"{idx} but the returned tensor is non-zero."
                    )
        if label.dtype not in (torch.int64, torch.long):
            raise TypeError(
                f"label must be a long tensor, got {label.dtype}."
            )
        if label.shape != ():
            raise ValueError(
                f"label must be a scalar tensor, got shape {tuple(label.shape)}."
            )

        return {
            "modalities": modalities,
            "presence_mask": presence_mask,
            "label": label,
        }


# ---------------------------------------------------------------------------
# Configuration loading helpers
# ---------------------------------------------------------------------------


def _load_yaml_config(path: Path) -> Mapping[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset configuration file not found at {path}.  Either "
            "supply a `config` dict directly, or set `config_path` to "
            "point at the YAML file."
        )
    try:
        import yaml  # PyYAML
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "PyYAML is required to load dataset configurations.  "
            "Install it with `pip install pyyaml`."
        ) from exc
    with open(path, "r") as f:
        return yaml.safe_load(f)


def _select_dataset_config(
    config: Mapping[str, Any], name: str
) -> Mapping[str, Any]:
    """Pick out the per-dataset block from a top-level config dict.

    The schema accepts either a ``datasets:`` top-level key (the
    canonical form) or a bare per-dataset block at top level (a
    convenience for embedded configs).
    """
    if "datasets" in config and isinstance(config["datasets"], Mapping):
        block = config["datasets"]
        if name not in block:
            raise KeyError(
                f"Dataset {name!r} not present in config; available: "
                f"{sorted(block)}."
            )
        return block[name]
    # Bare form: assume the top-level dict is itself the dataset block.
    return config
