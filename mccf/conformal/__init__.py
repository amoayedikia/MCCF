"""MCCF Module 7: Mondrian Conformal Calibrator.

Public API.

Example
-------
>>> from mccf.conformal import compute_score, MondrianCalibrator
>>>
>>> # Compute true-label non-conformity scores on the calibration set.
>>> cal_scores = compute_score(
...     combined_alpha=cal_alpha, labels_or_all_classes=cal_labels,
...     lambda_u=0.5, num_classes=K,
... )                                                       # (N_cal,)
>>>
>>> # Fit per-subset quantiles.
>>> calib = MondrianCalibrator(num_modalities=M, num_classes=K,
...                            lambda_u=0.5, alpha_target=0.1)
>>> info = calib.fit(cal_scores, cal_masks)                 # diagnostics dict
>>>
>>> # Compute per-class scores at inference time, then prediction sets.
>>> per_class_scores = compute_score(
...     combined_alpha=test_alpha, labels_or_all_classes="all",
...     lambda_u=0.5, num_classes=K,
... )                                                       # (B, K)
>>> sets = calib.predict_set(per_class_scores, test_masks)  # (B, K) bool
>>>
>>> # Evaluation utility.
>>> report = calib.coverage_report(per_class_scores, test_masks, test_labels)
"""

from .calibrator import MondrianCalibrator, compute_score

__all__ = ["MondrianCalibrator", "compute_score"]
