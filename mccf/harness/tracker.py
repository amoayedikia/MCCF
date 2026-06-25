"""Experiment-tracker abstractions for the training harness.

A ``Tracker`` is the thin interface through which the trainer logs
per-epoch scalars, configurations, and run summaries. Three
implementations are provided:

* :class:`NullTracker` — a no-op tracker for runs where logging is
  not desired (e.g., quick sanity checks). Always available.
* :class:`InMemoryTracker` — keeps a list of all logged events in a
  dict, suitable for inspection in tests (Test 10 of §8.6).
* :class:`TensorBoardTracker` — writes scalars to a TensorBoard event
  file. Falls back to :class:`InMemoryTracker` with a warning when
  ``tensorboard`` is not installed.

A future ``WandbTracker`` would slot in here without changes to the
trainer; it is intentionally not implemented in this initial harness
since it requires API-key handling that varies per user environment.
"""

from __future__ import annotations

import abc
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Union


class Tracker(abc.ABC):
    """Abstract interface implemented by all trackers."""

    @abc.abstractmethod
    def log_metrics(self, metrics: Dict[str, float], step: int) -> None:
        """Log a flat dict of scalar metrics at the given step."""

    @abc.abstractmethod
    def log_config(self, config: Dict[str, Any]) -> None:
        """Log the experiment configuration once at the start of the run."""

    @abc.abstractmethod
    def log_summary(self, summary: Dict[str, Any]) -> None:
        """Log a final, possibly nested summary (e.g. the coverage report)."""

    def close(self) -> None:
        """Optional resource cleanup; default no-op."""


class NullTracker(Tracker):
    """No-op tracker. All log calls are silently dropped."""

    def log_metrics(self, metrics: Dict[str, float], step: int) -> None:
        pass

    def log_config(self, config: Dict[str, Any]) -> None:
        pass

    def log_summary(self, summary: Dict[str, Any]) -> None:
        pass


class InMemoryTracker(Tracker):
    """Stores all logged events in dictionaries for in-process inspection.

    Useful in tests and notebooks: after a run, ``tracker.metrics`` is a
    list of ``(step, metrics_dict)`` tuples in the order they were
    logged.
    """

    def __init__(self) -> None:
        self.metrics: List[Dict[str, Any]] = []
        self.config: Optional[Dict[str, Any]] = None
        self.summary: Optional[Dict[str, Any]] = None

    def log_metrics(self, metrics: Dict[str, float], step: int) -> None:
        self.metrics.append({"step": step, **dict(metrics)})

    def log_config(self, config: Dict[str, Any]) -> None:
        self.config = dict(config)

    def log_summary(self, summary: Dict[str, Any]) -> None:
        self.summary = dict(summary)

    # Convenience accessors --------------------------------------------------

    def metric_keys(self) -> set:
        """Union of all keys ever logged."""
        keys: set = set()
        for entry in self.metrics:
            keys.update(entry.keys())
        keys.discard("step")
        return keys

    def steps(self) -> List[int]:
        return [int(entry["step"]) for entry in self.metrics]


class TensorBoardTracker(Tracker):
    """Writes scalars to a TensorBoard event file under ``log_dir``.

    If ``tensorboard`` is not installed, prints a warning and falls
    back to :class:`InMemoryTracker` behaviour.
    """

    def __init__(self, log_dir: Union[str, Path]) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._fallback: Optional[InMemoryTracker] = None
        try:
            from torch.utils.tensorboard import SummaryWriter
            self._writer = SummaryWriter(log_dir=str(self.log_dir))
        except ImportError:
            warnings.warn(
                "TensorBoardTracker: tensorboard is not installed; falling "
                "back to InMemoryTracker. Install with `pip install tensorboard`.",
                stacklevel=2,
            )
            self._writer = None
            self._fallback = InMemoryTracker()

    def log_metrics(self, metrics: Dict[str, float], step: int) -> None:
        if self._fallback is not None:
            self._fallback.log_metrics(metrics, step)
            return
        for k, v in metrics.items():
            try:
                self._writer.add_scalar(k, float(v), step)
            except (TypeError, ValueError):
                # Non-scalar (e.g. nested dict) — skip silently.
                pass

    def log_config(self, config: Dict[str, Any]) -> None:
        if self._fallback is not None:
            self._fallback.log_config(config)
            return
        # Serialize the config as a text "tag".
        import json
        try:
            self._writer.add_text("config", "```\n" + json.dumps(config, indent=2, default=str) + "\n```")
        except Exception:
            pass

    def log_summary(self, summary: Dict[str, Any]) -> None:
        if self._fallback is not None:
            self._fallback.log_summary(summary)
            return
        import json
        try:
            self._writer.add_text("summary", "```\n" + json.dumps(summary, indent=2, default=str) + "\n```")
        except Exception:
            pass

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()


def build_tracker(name: str, log_dir: Union[str, Path]) -> Tracker:
    """Build a tracker by name.

    Recognised names: ``"none"``, ``"memory"``, ``"tensorboard"``. The
    string is case-insensitive. Returns :class:`NullTracker` for
    ``"none"``, :class:`InMemoryTracker` for ``"memory"``, and
    :class:`TensorBoardTracker` for ``"tensorboard"``.
    """
    n = name.strip().lower()
    if n == "none":
        return NullTracker()
    if n == "memory":
        return InMemoryTracker()
    if n == "tensorboard":
        return TensorBoardTracker(log_dir=log_dir)
    raise ValueError(
        f"Unknown tracker {name!r}. Supported: 'none', 'memory', 'tensorboard'."
    )
