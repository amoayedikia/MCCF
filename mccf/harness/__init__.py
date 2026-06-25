"""MCCF Module 8: Training and Evaluation Harness.

Public API.

Example
-------
>>> from mccf.harness import load_config, MCCFTrainer
>>>
>>> config = load_config("configs/trainer_synthetic.yaml")
>>> trainer = MCCFTrainer(config)
>>> trainer.train()
>>> trainer.calibrate()
>>> report = trainer.evaluate(split="test", mask_strategy="stratified")
>>> baselines = {
...     name: trainer.run_baseline(name)
...     for name in ["mbt_temperature", "mbt_split_cp", "tmc"]
... }
"""

from .config import load_config, validate_config, merge_dicts
from .trainer import MCCFTrainer
from .tracker import (
    Tracker, NullTracker, InMemoryTracker, TensorBoardTracker, build_tracker,
)
from . import baselines

__all__ = [
    "MCCFTrainer",
    "load_config",
    "validate_config",
    "merge_dicts",
    "Tracker",
    "NullTracker",
    "InMemoryTracker",
    "TensorBoardTracker",
    "build_tracker",
    "baselines",
]
