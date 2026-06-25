"""Per-dataset loaders for :class:`MultiModalDataset`.

Each loader implements the :class:`_DatasetLoader` protocol and is
responsible for turning the dataset's storage layout into the standard
``(modalities, presence_mask, label)`` triple consumed by
:meth:`MultiModalDataset.__getitem__`.

Storage convention
------------------

All bundled loaders (except :class:`SyntheticLoader`) assume the data
has been preprocessed into NumPy ``.npy`` files in a fixed layout:

* one file per modality, of shape ``(N_total, *modality_shape)`` and any
  dtype convertible to ``torch``;
* one file ``labels.npy`` of shape ``(N_total,)`` containing integer
  class indices;
* one file ``presence.npy`` of shape ``(N_total, M)`` and dtype ``bool``,
  indicating which modalities are physically available per sample;
* per-split index files of shape ``(N_split,)`` containing integer
  indices into the master arrays, typically located under
  ``splits/{split}_indices.npy``.

The per-modality NumPy file is loaded with ``mmap_mode="r"``, so even
multi-gigabyte feature tensors do not need to fit in RAM.  Conversion to
``torch`` happens per-sample in ``load_sample``; the conversion copies
just the requested row, so the memory map is not pinned to a torch
tensor's lifetime.

This convention deliberately separates the dataset-specific raw-file
parsing (CSV joins, JPEG images, BERT tokenisation,
COVAREP features, etc.) from the loader.  The conversion of raw files
to this canonical layout is a one-off preprocessing step that lives
outside this module; see ``MCCF_Module_Specifications.md``, Section 1.7
("Out of Scope").
"""

from __future__ import annotations

import abc
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Loader protocol
# ---------------------------------------------------------------------------


class _DatasetLoader(abc.ABC):
    """Internal abstract base class for dataset-specific loaders.

    Subclasses populate the attributes ``modality_names``,
    ``modality_shapes``, ``num_classes``, and ``num_samples`` in their
    constructors, and implement :meth:`load_sample`.
    """

    modality_names: List[str]
    modality_shapes: Dict[str, Tuple[int, ...]]
    modality_dtypes: Dict[str, torch.dtype]
    num_classes: int
    num_samples: int

    @property
    def num_modalities(self) -> int:
        return len(self.modality_names)

    @abc.abstractmethod
    def load_sample(
        self, idx: int
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        """Return the modality dict, presence mask, and label for sample ``idx``."""


# ---------------------------------------------------------------------------
# Common .npy-array loader
# ---------------------------------------------------------------------------


class _ArrayLoader(_DatasetLoader):
    """Loader backed by per-modality NumPy ``.npy`` files.

    This is the workhorse implementation used by :class:`MMIMDbLoader`,
    :class:`CMUMOSEILoader`, :class:`IEMOCAPLoader`, and
    :class:`AVMNISTLoader`.  Each subclass
    differs only in its YAML configuration entry (modality names, shapes,
    file paths); the loading logic itself is identical, so it lives
    here and the public subclasses are thin shells primarily for
    documentation.
    """

    def __init__(self, root: Path, split: str, config: Mapping[str, Any]) -> None:
        root = Path(root)
        self._root = root
        self._split = split

        # --- metadata ----------------------------------------------------
        self.modality_names = list(config["modality_names"])
        self.num_classes = int(config["num_classes"])
        raw_shapes = config["modality_shapes"]
        self.modality_shapes = {
            name: tuple(int(s) for s in raw_shapes[name])
            for name in self.modality_names
        }
        raw_dtypes = config.get("modality_dtypes", {})
        self.modality_dtypes = {
            name: _parse_torch_dtype(raw_dtypes.get(name, "float32"))
            for name in self.modality_names
        }

        # --- locate per-modality / shared files -------------------------
        modality_files = config.get("modality_files") or {
            name: f"{name}.npy" for name in self.modality_names
        }
        labels_file = config.get("labels_file", "labels.npy")
        presence_file = config.get("presence_file", "presence.npy")
        split_index_files = config.get("splits", {})
        if split not in split_index_files:
            raise ValueError(
                f"Split {split!r} not found in dataset config; "
                f"available splits: {sorted(split_index_files.keys())}."
            )
        index_file = split_index_files[split]

        # --- load arrays ------------------------------------------------
        self._modality_arrays: Dict[str, np.ndarray] = {}
        for name in self.modality_names:
            path = root / modality_files[name]
            if not path.exists():
                raise FileNotFoundError(
                    f"Expected modality file for '{name}' at {path}."
                )
            arr = np.load(path, mmap_mode="r")
            expected_shape = self.modality_shapes[name]
            if arr.shape[1:] != expected_shape:
                raise ValueError(
                    f"Modality '{name}' has stored shape {arr.shape[1:]}, "
                    f"but config specifies {expected_shape}."
                )
            self._modality_arrays[name] = arr

        labels_path = root / labels_file
        if not labels_path.exists():
            raise FileNotFoundError(f"Expected labels file at {labels_path}.")
        self._labels = np.load(labels_path, mmap_mode="r")

        presence_path = root / presence_file
        if not presence_path.exists():
            raise FileNotFoundError(f"Expected presence file at {presence_path}.")
        presence = np.load(presence_path, mmap_mode="r")
        if presence.shape[1] != self.num_modalities:
            raise ValueError(
                f"presence.npy has {presence.shape[1]} columns but the "
                f"dataset has {self.num_modalities} modalities."
            )
        # Convert to bool view once; cheap because mmap is read-only.
        self._presence = presence.astype(bool, copy=False)

        index_path = root / index_file
        if not index_path.exists():
            raise FileNotFoundError(f"Expected split index file at {index_path}.")
        self._indices = np.asarray(np.load(index_path), dtype=np.int64)
        self.num_samples = int(self._indices.shape[0])

        # --- invariant: presence is never all-zero ----------------------
        # Check this for the indices that this split will actually serve.
        split_presence = self._presence[self._indices]
        if not split_presence.any(axis=1).all():
            bad = int((~split_presence.any(axis=1)).sum())
            raise ValueError(
                f"{bad} sample(s) in split {split!r} have an all-zero "
                "presence mask; this would violate the invariant in "
                "Section 1.4 of the module specification."
            )

    def __len__(self) -> int:
        return self.num_samples

    def load_sample(
        self, idx: int
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        if idx < 0 or idx >= self.num_samples:
            raise IndexError(idx)
        master_idx = int(self._indices[idx])

        presence_row = torch.from_numpy(
            np.ascontiguousarray(self._presence[master_idx])
        ).bool()

        modalities: Dict[str, torch.Tensor] = {}
        for m, name in enumerate(self.modality_names):
            target_dtype = self.modality_dtypes[name]
            if presence_row[m].item():
                raw = np.ascontiguousarray(self._modality_arrays[name][master_idx])
                tensor = torch.from_numpy(raw).to(target_dtype).clone()
            else:
                # Absent modality: zero-fill of the correct shape and dtype.
                tensor = torch.zeros(self.modality_shapes[name], dtype=target_dtype)
            modalities[name] = tensor

        label_value = int(self._labels[master_idx])
        if not 0 <= label_value < self.num_classes:
            raise ValueError(
                f"Sample {master_idx} has label {label_value}, outside "
                f"the legal range [0, {self.num_classes})."
            )
        label = torch.tensor(label_value, dtype=torch.long)

        return modalities, presence_row, label


def _parse_torch_dtype(name: str) -> torch.dtype:
    """Map a string like ``'float32'`` or ``'long'`` to a torch dtype."""
    mapping = {
        "float16": torch.float16,
        "float32": torch.float32,
        "float64": torch.float64,
        "bfloat16": torch.bfloat16,
        "int8": torch.int8,
        "int16": torch.int16,
        "int32": torch.int32,
        "int64": torch.int64,
        "long": torch.int64,
        "bool": torch.bool,
    }
    if name not in mapping:
        raise ValueError(
            f"Unsupported dtype {name!r}; supported: {sorted(mapping)}."
        )
    return mapping[name]


# ---------------------------------------------------------------------------
# Public per-dataset loaders
# ---------------------------------------------------------------------------


class MMIMDbLoader(_ArrayLoader):
    """Loader for MM-IMDb (image + text, 23-genre multi-label task).

    Notes
    -----
    MM-IMDb is natively a multi-label classification dataset, but the
    MCCF reference implementation treats it as single-label by selecting
    one genre per film during preprocessing (typically the most common
    primary genre).  The loader itself only sees integer labels.
    """


class CMUMOSEILoader(_ArrayLoader):
    """Loader for CMU-MOSEI (text + audio + visual sentiment classification)."""


class AVMNISTLoader(_ArrayLoader):
    """Loader for AVMNIST (audio + image MNIST digit classification).

    A two-modality benchmark commonly used in the missing-modality
    literature: the image modality is a ``28 x 28`` MNIST digit and the
    audio modality is a spectrogram of the corresponding spoken digit
    from Free Spoken Digit Dataset.  Labels are the digit class
    ``{0, 1, ..., 9}``.
    """


class IEMOCAPLoader(_ArrayLoader):
    """Loader for IEMOCAP (text + audio + visual + motion-capture emotion).

    A four-modality benchmark widely used in the missing-modality and
    multimodal-emotion literature.  The canonical modality ordering in
    the bundled config is text (GloVe embeddings), audio (COVAREP or
    Mel-spectrogram features), visual (Facet or OpenFace features), and
    motion (head and hand motion-capture features).

    Labels follow the standard four-emotion subset commonly used in the
    literature: ``{0: angry, 1: happy, 2: neutral, 3: sad}``.  The
    six-emotion variant (adding ``frustrated`` and ``excited``) is
    obtained by setting ``num_classes: 6`` and updating the label map
    in your preprocessing script.
    """


class URFUNNYLoader(_ArrayLoader):
    """Loader for UR-FUNNY (text + audio + visual humor detection).

    A three-modality binary classification benchmark from TED talks
    (Hasan et al., 2019). The canonical modality ordering in the
    bundled config is text (GloVe-300 over T timesteps), audio
    (COVAREP, 81-d per timestep -- note: different from MOSEI's 74-d),
    and visual (OpenFace2, 75-d per timestep -- different from MOSEI's
    35-d Facet).

    Labels are binary: ``{0: not humorous, 1: humorous}``.  Each sample
    corresponds to a video utterance from a TED talk: label 1 means a
    punchline immediately followed by audience laughter, label 0 means
    a non-punchline utterance from the same speakers.

    Layout matches CMU-MOSEI conventions for direct comparability of
    Section 4 analyses: the loader is a thin wrapper around the same
    ``_ArrayLoader`` parent, expecting ``text.npy``, ``audio.npy``,
    ``visual.npy``, ``labels.npy`` and ``presence.npy`` under ``root``,
    with split-index files under ``root/splits/``.
    """


class SyntheticLoader(_DatasetLoader):
    """In-memory random-data loader for testing and development.

    Generates a synthetic multimodal dataset with configurable number of
    modalities, classes, and samples.  Useful for running the validation
    tests of Modules 1 through 8 without requiring real data on disk.

    Configuration keys recognised (all optional except those listed):

    * ``num_modalities`` (int): number of modalities (default 4).
    * ``num_classes`` (int): number of classes (default 3).
    * ``num_samples`` (dict): number of samples per split, keyed by
      ``"train"``, ``"calibration"``, and ``"test"``.  Defaults to
      ``{"train": 200, "calibration": 1500, "test": 500}``.
    * ``modality_dim`` (int): dimensionality of each modality's flat
      feature vector (default 32).
    * ``presence_mode`` (str): either ``"all_present"`` (no missingness
      at the storage layer) or ``"random"`` (each modality marked
      present with probability 0.85 per sample, with all-zero rows
      rejected and resampled).  Defaults to ``"all_present"`` so that
      the synthetic dataset itself does not introduce missingness --
      ``MaskSampler`` is the canonical source of missingness during
      training.
    * ``seed`` (int): random seed (default 0).
    """

    def __init__(self, root: Path, split: str, config: Mapping[str, Any]) -> None:
        self._split = split

        M = int(config.get("num_modalities", 4))
        K = int(config.get("num_classes", 3))
        d = int(config.get("modality_dim", 32))
        seed = int(config.get("seed", 0))
        presence_mode = str(config.get("presence_mode", "all_present"))

        per_split = dict(
            config.get(
                "num_samples",
                {"train": 200, "calibration": 1500, "test": 500},
            )
        )
        if split not in per_split:
            raise ValueError(
                f"Split {split!r} not configured; available: {sorted(per_split)}."
            )
        N = int(per_split[split])

        self.modality_names = [f"modality_{m}" for m in range(M)]
        self.modality_shapes = {name: (d,) for name in self.modality_names}
        self.modality_dtypes = {name: torch.float32 for name in self.modality_names}
        self.num_classes = K
        self.num_samples = N

        # Use a per-split generator so train/calibration/test get
        # different but deterministic samples.
        split_index = ["train", "calibration", "test"].index(split) if split in ("train", "calibration", "test") else 99
        rng = np.random.default_rng(seed + 1000 * split_index)

        # Latent class structure: each class has a random centroid in
        # each modality; samples are centroid + noise. The centroids
        # are drawn from a SEPARATE generator with a split-independent
        # seed so that train, calibration, and test all come from the
        # SAME generative distribution (different samples, same class
        # structure). Sharing the centroids is what makes the splits
        # exchangeable — without it, the Mondrian conformal guarantee
        # is silently violated because the model trained on `train`
        # has never seen `calibration` or `test` centroids.
        centroid_rng = np.random.default_rng(seed)
        centroids = centroid_rng.standard_normal(size=(K, M, d)).astype(np.float32)
        labels = rng.integers(low=0, high=K, size=(N,), dtype=np.int64)
        features = np.zeros((N, M, d), dtype=np.float32)
        for m in range(M):
            features[:, m, :] = centroids[labels, m, :] + 0.5 * rng.standard_normal(
                size=(N, d)
            ).astype(np.float32)
        self._features = features
        self._labels = labels

        # Presence.
        if presence_mode == "all_present":
            presence = np.ones((N, M), dtype=bool)
        elif presence_mode == "random":
            presence = rng.random(size=(N, M)) < 0.85
            # Reject all-zero rows by setting one random modality to present.
            zero_rows = ~presence.any(axis=1)
            if zero_rows.any():
                forced = rng.integers(low=0, high=M, size=(int(zero_rows.sum()),))
                rows = np.where(zero_rows)[0]
                presence[rows, forced] = True
        else:
            raise ValueError(
                f"Unrecognised presence_mode {presence_mode!r}; expected "
                "'all_present' or 'random'."
            )
        self._presence = presence
        # Zero out absent-modality rows on disk to match the contract
        # that absent modalities are stored as exact zeros.
        for m in range(M):
            absent_rows = ~self._presence[:, m]
            self._features[absent_rows, m, :] = 0.0

    def __len__(self) -> int:
        return self.num_samples

    def load_sample(
        self, idx: int
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        if idx < 0 or idx >= self.num_samples:
            raise IndexError(idx)
        presence_row = torch.from_numpy(self._presence[idx].copy()).bool()
        modalities: Dict[str, torch.Tensor] = {}
        for m, name in enumerate(self.modality_names):
            if presence_row[m].item():
                tensor = torch.from_numpy(self._features[idx, m].copy())
            else:
                tensor = torch.zeros(self.modality_shapes[name], dtype=torch.float32)
            modalities[name] = tensor
        label = torch.tensor(int(self._labels[idx]), dtype=torch.long)
        return modalities, presence_row, label


# ---------------------------------------------------------------------------
# Loader registry
# ---------------------------------------------------------------------------


LOADER_REGISTRY: Dict[str, type] = {
    "mm_imdb": MMIMDbLoader,
    "cmu_mosei": CMUMOSEILoader,
    "iemocap": IEMOCAPLoader,
    "urfunny": URFUNNYLoader,
    "avmnist": AVMNISTLoader,
    "synthetic": SyntheticLoader,
}
