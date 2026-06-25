"""Configuration validation for the training harness.

The trainer consumes a single YAML configuration that fully determines
an experimental run (spec §8.4: "no implicit defaults in the trainer
that are not exposed in the configuration"). This module defines the
required structure and provides a validator that raises a clear error
if any required field is missing.

The schema is intentionally a nested dict of strings keyed on the
hierarchical YAML structure, not a dataclass / pydantic model: it
keeps the dependency surface small and the error messages
self-explanatory.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import yaml


# ---------------------------------------------------------------------------
# Required-field schema
# ---------------------------------------------------------------------------


# Each entry is the dotted path to a required leaf. Validation reports
# every missing field, not just the first, so users can fix the config
# in one editing pass.
REQUIRED_FIELDS: List[str] = [
    "experiment.name",
    "experiment.seed",
    "experiment.output_dir",
    "experiment.tracker",

    "dataset.name",
    "dataset.root",
    "dataset.config_path",

    "encoders.config_path",
    "mbt.config_path",

    "evidential.e_max",
    "evidential.activation",

    "loss.lambda_kl_max",
    "loss.lambda_set",
    "loss.lambda_div",
    "loss.annealing_length",
    "loss.alpha_target",
    "loss.temperature",
    "loss.use_conftr_from_epoch",

    "training.num_epochs",
    "training.batch_size",
    "training.optimiser",
    "training.learning_rate",
    "training.weight_decay",
    "training.gradient_clip_norm",
    "training.scheduler",
    "training.warmup_epochs",
    "training.p_mod",
    "training.checkpoint_every_n_epochs",
    "training.val_fraction",

    "calibration.lambda_u",
    "calibration.alpha_target",
    "calibration.min_subset_size_warn",
    "calibration.cluster_underpopulated_subsets",
    "calibration.mask_sampling_for_calibration",

    "evaluation.test_mask_strategy",
    "evaluation.baselines",
]


SUPPORTED_OPTIMISERS = {"adam", "adamw", "sgd"}
SUPPORTED_SCHEDULERS = {"cosine", "constant", "step", "none"}
SUPPORTED_TRACKERS = {"none", "memory", "tensorboard"}
SUPPORTED_MASK_STRATEGIES = {"stratified", "natural", "all_present"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_nested(d: Dict[str, Any], dotted: str) -> Tuple[bool, Any]:
    """Look up a dotted-path key. Returns ``(found, value)``."""
    cur: Any = d
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return False, None
        cur = cur[part]
    return True, cur


def load_config(path: Union[str, Path]) -> Dict[str, Any]:
    """Load a YAML config and validate the required fields.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    ValueError
        If any required field is missing, or if a known field has an
        unsupported value (e.g. unknown optimiser name).
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config not found: {p}")
    with p.open("r") as f:
        config = yaml.safe_load(f) or {}
    validate_config(config)
    return config


def validate_config(config: Dict[str, Any]) -> None:
    """Validate a config dict, raising ``ValueError`` if anything is wrong.

    The error message lists *every* missing required field, not just the
    first — debugging a malformed config is much faster when the user
    can fix everything in one editing pass.
    """
    missing = [f for f in REQUIRED_FIELDS if not _get_nested(config, f)[0]]
    if missing:
        raise ValueError(
            "Config is missing required fields:\n  - "
            + "\n  - ".join(missing)
        )

    # Field-level value checks.
    errors: List[str] = []

    _, opt = _get_nested(config, "training.optimiser")
    if str(opt).lower() not in SUPPORTED_OPTIMISERS:
        errors.append(
            f"training.optimiser={opt!r} not in {sorted(SUPPORTED_OPTIMISERS)}"
        )

    _, sched = _get_nested(config, "training.scheduler")
    if str(sched).lower() not in SUPPORTED_SCHEDULERS:
        errors.append(
            f"training.scheduler={sched!r} not in {sorted(SUPPORTED_SCHEDULERS)}"
        )

    _, tr = _get_nested(config, "experiment.tracker")
    if str(tr).lower() not in SUPPORTED_TRACKERS:
        errors.append(
            f"experiment.tracker={tr!r} not in {sorted(SUPPORTED_TRACKERS)}"
        )

    _, cm = _get_nested(config, "calibration.mask_sampling_for_calibration")
    if str(cm).lower() not in {"stratified", "bernoulli"}:
        errors.append(
            f"calibration.mask_sampling_for_calibration={cm!r} "
            f"not in ['stratified', 'bernoulli']"
        )

    _, tm = _get_nested(config, "evaluation.test_mask_strategy")
    if str(tm).lower() not in SUPPORTED_MASK_STRATEGIES:
        errors.append(
            f"evaluation.test_mask_strategy={tm!r} "
            f"not in {sorted(SUPPORTED_MASK_STRATEGIES)}"
        )

    _, baselines = _get_nested(config, "evaluation.baselines")
    if not isinstance(baselines, list):
        errors.append(
            f"evaluation.baselines must be a list, got {type(baselines).__name__}"
        )

    _, vf = _get_nested(config, "training.val_fraction")
    if not (isinstance(vf, (int, float)) and 0.0 <= float(vf) < 1.0):
        errors.append(
            f"training.val_fraction={vf!r} must be in [0.0, 1.0)"
        )

    _, p_mod = _get_nested(config, "training.p_mod")
    if not (isinstance(p_mod, (int, float)) and 0.0 < float(p_mod) <= 1.0):
        errors.append(
            f"training.p_mod={p_mod!r} must be in (0.0, 1.0]"
        )

    _, alpha = _get_nested(config, "calibration.alpha_target")
    if not (isinstance(alpha, (int, float)) and 0.0 < float(alpha) < 1.0):
        errors.append(
            f"calibration.alpha_target={alpha!r} must be in (0.0, 1.0)"
        )

    if errors:
        raise ValueError(
            "Config has invalid values:\n  - " + "\n  - ".join(errors)
        )


# ---------------------------------------------------------------------------
# Read-only deep merge utility
# ---------------------------------------------------------------------------


def merge_dicts(base: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Recursive non-mutating merge: ``overrides`` wins at every leaf."""
    out: Dict[str, Any] = dict(base)
    for k, v in overrides.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = merge_dicts(out[k], v)
        else:
            out[k] = v
    return out
