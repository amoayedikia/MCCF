"""MCCF Module 6: Loss Functions.

Public API.

Example
-------
>>> from mccf.loss import edl_loss, kl_to_uniform, conftr_set_size_penalty
>>> from mccf.loss import aux_reconstruction_loss, TotalLoss
>>>
>>> # Standalone components
>>> loss_edl = edl_loss(alpha, labels, num_classes=K)
>>> loss_kl  = kl_to_uniform(alpha, labels, num_classes=K)
>>>
>>> # Composite (used inside the training loop)
>>> total_loss = TotalLoss(
...     lambda_kl_max=1.0, lambda_set=0.01, lambda_div=0.1,
...     annealing_length=10, alpha_target=0.1, temperature=1.0,
...     use_conftr=False,
... )
>>> out = total_loss({
...     "combined_alpha": alpha, "per_modality_alpha": per_mod_alpha,
...     "scores": scores, "labels": labels,
...     "bottleneck_repr": h_bn, "per_modality_embeddings": embeds,
...     "presence_mask": mask, "reconstruction_heads": recon_heads,
...     "epoch": current_epoch,
... })
>>> out["total"].backward()
"""

from .losses import (
    edl_loss,
    kl_to_uniform,
    conftr_set_size_penalty,
    aux_reconstruction_loss,
    TotalLoss,
)

__all__ = [
    "edl_loss",
    "kl_to_uniform",
    "conftr_set_size_penalty",
    "aux_reconstruction_loss",
    "TotalLoss",
]
